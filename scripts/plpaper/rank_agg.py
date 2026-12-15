#!/usr/bin/env python3
"""2026-12-15, Polish chopper paper (OPI reviewer question: is "mean p(KEEP) of the top-16 tokens" a sound relevance score, better
than a separate ranking head, and is it biased by passage / chop length?).
For every pool (question + 16 passages) of plpqval + plqaval (val) and a sample of plpq + plqa (train) it runs the released Polish
chopper (pl-ModernBERT-base, chopper_rag variant plmodernbert-base) ONCE and stores per passage: token p(KEEP) vector, token count,
mean-pooled last hidden state, gold relevance (= passage holds a labelled span) and gold span chars.
Then: (1) nDCG@10 / MRR / Hit@1 on val for aggregations max, top-k mean (k=1..64), mean of all, sum, kept-token count, sum/sqrt(n);
(2) length bias: Spearman(score, passage tokens) among non-relevant passages, and Spearman(score, kept tokens) among relevant ones;
(3) separate ranking heads trained on the TRAIN features with a listwise softmax loss: linear and MLP on the pooled hidden state,
and the same plus the top-16 score as an input; evaluated on val (3 seeds).
usage: rank_agg.py <out dir> [n_train]"""
import json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, "/home/wii/Projects/certain/release/integrations/chopper-rag")
from chopper_rag.core import Chopper
OUT = sys.argv[1]; NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
os.makedirs(OUT, exist_ok=True)
P = "/media/wii/bigdata/rr/pack"
m = Chopper.from_pretrained(variant="plmodernbert-base", device="cuda")
torch.manual_seed(0); rng = np.random.default_rng(0)


def rows(split, n=None):
    ctx = [json.loads(l) for l in open(f"{P}/ctx_{split}.jsonl")]
    qw = {}
    for l in open(f"{P}/qw_{split}.jsonl"):
        d = json.loads(l); qw[d["row"]] = d
    idx = list(range(len(ctx)))
    if n and n < len(idx):
        idx = sorted(rng.choice(idx, n, replace=False).tolist())
    for i in idx:
        sp = qw.get(i, {}).get("spans", [])
        gold = {}
        for (pi, a, b) in sp:
            gold[pi] = gold.get(pi, 0) + (b - a)
        yield split, i, ctx[i]["question"], [p["text"] for p in ctx[i]["passages"]], gold


@torch.no_grad()
def featurize(q, passages):
    head = f"Question: {q}"; s = head; spans = []
    for t in passages:
        s += m.sep; spans.append((len(s), len(s) + len(t))); s += t
    e = m.tokenizer(s, return_offsets_mapping=True, truncation=True, max_length=8192, return_tensors="pt")
    off = e.pop("offset_mapping")[0].numpy()
    h = m.encoder(**{k: v.to("cuda") for k, v in e.items()}).last_hidden_state[0].float()
    p = torch.sigmoid(h @ m.heads["keep.weight"].T + m.heads["keep.bias"])[:, 0].cpu().numpy()
    hc = h.cpu().numpy(); st, en = off[:, 0], off[:, 1]
    out = []
    for (a, b) in spans:
        mask = (st >= a) & (en <= b) & (en > st)
        if not mask.any():
            out.append(None); continue
        out.append((p[mask].astype(np.float32), hc[mask].mean(0).astype(np.float16)))
    return out


def collect(splits, n=None, tag=""):
    data = []
    t0 = time.time()
    for sp in splits:
        for split, i, q, ps, gold in rows(sp, n):
            f = featurize(q, ps)
            items = [(j, f[j][0], f[j][1], int(j in gold), gold.get(j, 0)) for j in range(len(ps)) if f[j] is not None]
            if items:
                data.append((split, i, items))
    print(f"{tag}: {len(data)} pools in {time.time() - t0:.0f}s", flush=True)
    return data


def ndcg10(scores, rel):
    o = np.argsort(-np.asarray(scores), kind="stable")[:10]
    dcg = sum(rel[j] / math.log2(r + 2) for r, j in enumerate(o))
    ideal = sorted(rel, reverse=True)[:10]; idcg = sum(x / math.log2(r + 2) for r, x in enumerate(ideal))
    return dcg / idcg


def evaluate(data, fn):
    nd, mrr, h1 = [], [], []
    for _, _, items in data:
        rel = [it[3] for it in items]
        if not any(rel):
            continue
        sc = [fn(it) for it in items]
        # pessimistic ties: a relevant passage tied with a non-relevant one ranks below it
        key = [(-s, r) for s, r in zip(sc, rel)]
        o = sorted(range(len(items)), key=lambda j: key[j])
        nd.append(ndcg10([-k[0] for k in key], rel) if len(set(sc)) == len(sc) else
                  sum(rel[j] / math.log2(r + 2) for r, j in enumerate(o[:10])) /
                  sum(x / math.log2(r + 2) for r, x in enumerate(sorted(rel, reverse=True)[:10])))
        first = next(r for r, j in enumerate(o) if rel[j]); mrr.append(1 / (first + 1)); h1.append(float(first == 0))
    return np.mean(nd), np.mean(mrr), np.mean(h1), len(nd)


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation) if len(a) > 2 else float("nan")


val = collect(["plpqval", "plqaval"], n=int(os.environ.get("NVAL", "0")) or None, tag="val")
AGG = {"max": lambda v: v.max(), "mean_all": lambda v: v.mean(), "sum_all": lambda v: v.sum(),
       "kept_tokens(p>0.5)": lambda v: float((v > 0.5).sum()), "sum/sqrt(n)": lambda v: v.sum() / math.sqrt(len(v))}
for k in (1, 4, 8, 16, 32, 64):
    AGG[f"top{k}_mean"] = (lambda kk: lambda v: np.sort(v)[-kk:].mean())(k)
res = {"aggregations": {}, "length_bias": {}, "heads": {}}
for name, f in AGG.items():
    r = {}
    for sub in ("plpqval", "plqaval", "all"):
        d = [x for x in val if sub == "all" or x[0] == sub]
        nd, mrr, h1, n = evaluate(d, lambda it: f(it[1]))
        r[sub] = {"ndcg10": round(nd, 4), "mrr": round(mrr, 4), "hit1": round(h1, 4), "n": n}
    neg = [(f(it[1]), len(it[1])) for _, _, items in val for it in items if not it[3]]
    pos = [(f(it[1]), float((it[1] > 0.5).sum()), it[4], len(it[1])) for _, _, items in val for it in items if it[3]]
    res["aggregations"][name] = r
    res["length_bias"][name] = {"spearman_score_vs_len_nonrel": round(spearman(*zip(*neg)), 3),
                                "spearman_score_vs_len_rel": round(spearman([x[0] for x in pos], [x[3] for x in pos]), 3),
                                "spearman_score_vs_kept_rel": round(spearman([x[0] for x in pos], [x[1] for x in pos]), 3),
                                "spearman_score_vs_goldspan_rel": round(spearman([x[0] for x in pos], [x[2] for x in pos]), 3)}
    print(name, r["all"], res["length_bias"][name], flush=True)

# length-matched check: within each pool, does the longer of two non-relevant passages score higher? (top16 vs sum)
for name in ("top16_mean", "sum_all", "mean_all", "max"):
    f = AGG[name]; w = t = 0
    for _, _, items in val:
        ng = [it for it in items if not it[3]]
        for a in range(len(ng)):
            for b in range(a + 1, len(ng)):
                la, lb = len(ng[a][1]), len(ng[b][1])
                if la == lb:
                    continue
                t += 1; w += (f(ng[a][1]) > f(ng[b][1])) == (la > lb)
    res["length_bias"][name]["share_longer_nonrel_scores_higher"] = round(w / t, 3)
    print(name, "longer non-relevant scores higher in", round(w / t, 3), "of pairs", flush=True)

LOSS = os.environ.get("LOSS", "listwise")   # 2026-12-15: LOSS=ranknet for the pairwise head Marek suggested
train = collect(["plpq", "plqa"], n=NTR // 2, tag="train")


def tensors(data, with_score):
    out = []
    for _, _, items in data:
        rel = np.array([it[3] for it in items], dtype=np.float32)
        if rel.sum() == 0:
            continue
        x = np.stack([it[2].astype(np.float32) for it in items])
        if with_score:
            s = np.array([[np.sort(it[1])[-16:].mean()] for it in items], dtype=np.float32)
            x = np.concatenate([x, s * 10], 1)
        out.append((torch.tensor(x), torch.tensor(rel)))
    return out


for arch in ("linear", "mlp"):
    for with_score in (False, True):
        scores = []
        for seed in range(3):
            torch.manual_seed(seed)
            tr, va = tensors(train, with_score), tensors(val, with_score)
            dim = tr[0][0].shape[1]
            net = torch.nn.Linear(dim, 1) if arch == "linear" else torch.nn.Sequential(torch.nn.Linear(dim, 256), torch.nn.GELU(), torch.nn.Linear(256, 1))
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
            for ep in range(8):
                perm = np.random.default_rng(seed + ep).permutation(len(tr))
                for k in perm:
                    x, rel = tr[k]
                    logit = net(x)[:, 0]
                    if LOSS == "ranknet":   # RankNet: logistic loss on every (relevant, non-relevant) pair of the pool
                        d = logit[rel > 0][:, None] - logit[rel == 0][None, :]
                        loss = torch.nn.functional.softplus(-d).mean() if d.numel() else logit.sum() * 0
                    else:
                        loss = -(torch.log_softmax(logit, 0) * (rel / rel.sum())).sum()
                    opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                vs = [net(x)[:, 0].numpy() for x, _ in va]
            # evaluate on the same val pools (those with a relevant passage) in the same order
            it = iter(vs); d2 = []
            for sp, i, items in val:
                if not any(x[3] for x in items):
                    continue
                s = next(it); d2.append((sp, i, [(j, None, None, items[j][3], 0, float(s[j])) for j in range(len(items))]))
            nd, mrr, h1, n = evaluate(d2, lambda x: x[5])
            scores.append((nd, mrr, h1))
        a = np.array(scores)
        key = f"{arch}{'+top16' if with_score else ''}{'' if LOSS == 'listwise' else '+' + LOSS}"
        res["heads"][key] = {"ndcg10": round(a[:, 0].mean(), 4), "ndcg10_sd": round(a[:, 0].std(), 4), "mrr": round(a[:, 1].mean(), 4),
                             "hit1": round(a[:, 2].mean(), 4), "train_pools": len(tensors(train, False))}
        print("head", key, res["heads"][key], flush=True)
json.dump(res, open(f"{OUT}/rank_agg{'' if LOSS == 'listwise' else '_' + LOSS}.json", "w"), indent=1)
print("RANK_AGG DONE", flush=True)
