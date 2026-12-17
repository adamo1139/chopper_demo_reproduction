#!/usr/bin/env python
"""mmBERT chopper, pass 1 (2026-10-29, user: "switch to mmbert with conversation tail and top 16 snippets, and decisions
search / answer"; "use mmbert a few times, starting with snippets, finishing with a lot of short fragments after a longer
conversation tail"). jhu-clsp/mmBERT-base (0.31B, MIT, 8k context, bidirectional) reads ONE input:
    "Question: <conversation tail>" [SEP] passage 1 [SEP] … passage 16          (≤ --max-len tokens)
and predicts
  * KEEP per token  — target: Qwen3-14B fragment quotes (mm_qwen_labels.py, character spans → tokens by offsets)
  * a decision at [CLS] — ANSWER if every hop's gold passage is among the 16 (ctx allin), else SEARCH
Losses: balanced BCE on KEEP (mean over kept + mean over not-kept tokens, /2) + class-balanced CE on the decision.
Eval on val: KEEP P/R/F1 vs Qwen (threshold sweep), fragments/q and tokens/fragment, answer string inside the kept
text, decision accuracy per class. One epoch over the train contexts (project rule), batch --accum.
usage: .venv-gen/bin/python mm_train.py <mm dir> <out dir> [--lr 3e-5] [--accum 4] [--max-len 8192] [--eval-every 1000]"""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.distributed as dist
from datetime import timedelta
from ddp_rows import batches
from pathlib import Path
import ddp_state
import ddp_fast
import microbatch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

ap = argparse.ArgumentParser()
ap.add_argument("mm"); ap.add_argument("out")
ap.add_argument("--base", default="jhu-clsp/mmBERT-base")
ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--head-lr", type=float, default=1e-3)
ap.add_argument("--accum", type=int, default=4); ap.add_argument("--max-len", type=int, default=8192)
ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--smoke", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--hop-w", type=float, default=1.0, help="weight of kept tokens in later-hop gold passages (group >= 1); 2026-11-08: MuSiQue keeps hop 1 98%% of the time but hop 2 only 58%%")
ap.add_argument("--keep-w", type=float, default=0.5, help="KEEP loss share of the kept tokens (2026-11-06: 0.5 = balanced, which with ~5% kept tokens weighs a kept token ~19x and tells every row it holds an answer)")
ap.add_argument("--train-splits", default="train", help="comma list of ctx_/qw_ file tags to train on (e.g. train,train2)")
ap.add_argument("--val-split", default="val", help="ctx_/qw_ tag to evaluate on (val, wval)")
ap.add_argument("--eval-only", default="", help="chopper.pt (or an older reader.pt) to load; evaluate on val and dump preds, no training")
ap.add_argument("--curriculum", default="", help="2026-11-11 quality curriculum: 'split:a,b,c;split:a,b,c' = share of each split's rows put in "
                "phase A / B / C (shuffled within a phase, phases in order); splits not listed are spread evenly. Empty = one shuffled pool")
ap.add_argument("--lr-shape", default="cosine", help="cosine (old) | flat-anneal: flat LR, linear decay over the last --anneal share (memory: ties cosine)")
ap.add_argument("--anneal", type=float, default=0.25)
ap.add_argument("--recycle", type=int, default=0, help="2026-11-10 multi-hop chopper: re-run the LAST N encoder layers a second time with the "
                "first pass's KEEP probability added to every token (zero-initialised projection, AlphaFold-style recycling); loss on both passes, "
                "the second pass is the output. 0 = one pass (the old chopper)")
ap.add_argument("--win-overlap", type=int, default=64, help="2026-11-14: overlap between windows when the base has ≤1024 positions (polish-roberta)")
ap.add_argument("--rec-w1", type=float, default=0.5, help="weight of the first pass's KEEP loss when recycling")
ap.add_argument("--init", default="", help="chopper.pt (or an older reader.pt) to CONTINUE training from (fresh optimiser and schedule)")
ap.add_argument("--merge-gap", type=int, default=0, help="decode: fill gaps of ≤ this many tokens between kept tokens")
ap.add_argument("--min-run", type=int, default=1, help="decode: drop kept runs shorter than this many tokens")
ap.add_argument("--pred-thr", type=float, default=0.5, help="KEEP threshold for the dumped fragments (2026-10-29: p>0.5 "
                "keeps ~12% where Qwen keeps ~2%; p>0.9 = P .36 R .53)")
ap.add_argument("--wandb", action="store_true")
ap.add_argument("--resume-every", type=int, default=0, help="DDP optimizer updates per rolling save")
ap.add_argument("--stop-after-save", action="store_true", help=argparse.SUPPRESS)
ap.add_argument("--compile", action="store_true")
ap.add_argument("--microbatch",type=int,default=1)
ap.add_argument("--fast", action="store_true")
ap.add_argument("--benchmark", type=int, default=0)
import perf_options
perf_options.add_options(ap)
ap.add_argument("--filter-variant", choices=("dropped","pruned","random","keep-flagged"))
A = ap.parse_args()
vectorize = A.fast or A.vectorize_labels
checkpoint_limit = A.checkpoint_above if A.checkpoint_above is not None else (4096 if A.fast else 0)
world = int(os.environ.get("WORLD_SIZE", "1"))
rank = int(os.environ.get("RANK", "0"))
if min(A.microbatch, A.accum, A.eval_every) < 1:
    ap.error("Expected positive batch sizes and evaluation interval")
if A.microbatch > 1 and A.recycle:
    ap.error("Recycling is a single-example experiment")
A.world_size = world
if world > 1:
    if world != 4 or A.eval_only or A.recycle or (A.fast and A.accum != 1):
        ap.error("DDP requires 4 ranks, no recycling or eval-only, and accum 1 for fast mode")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
os.makedirs(A.out, exist_ok=True)
dev = "cuda"; torch.manual_seed(A.seed); random.seed(A.seed)
LOG = open(os.path.join(A.out, "train.log"), "a") if rank == 0 else None


def log(s):
    if rank != 0: return
    s = time.strftime("%H:%M:%S ") + s; print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


tk = AutoTokenizer.from_pretrained(A.base)
SEP = f" {tk.sep_token} " if tk.sep_token else "\n\n"


def load(split):
    C = [json.loads(l) for l in open(f"{A.mm}/ctx_{split}.jsonl")]
    L = {(d["dataset"], d["row"]): d for d in map(json.loads, open(f"{A.mm}/qw_{split}.jsonl"))}
    rows = [(c, L[(c["dataset"], c["row"])]) for c in C if (c["dataset"], c["row"]) in L]
    if A.filter_variant and split not in ("val","hs"):
        import random_control
        if len(rows) != len(C) or len(rows) != len(L):
            raise ValueError(f"Unmatched training labels in {split}")
        rows = random_control.control_rows(rows, Path(A.mm)/f"ctx_{split}.jsonl",
                                          Path(A.mm)/f"qw_{split}.jsonl", A.filter_variant)
    return rows


def encode(c, lab):
    """one input string, its tokens (with char offsets), per-token KEEP targets, the decision target"""
    s = f"Question: {c['question']}"; p0 = []
    for p in c["passages"]:
        s += SEP; p0.append(len(s)); s += p["text"].strip()
    lead = [len(p["text"]) - len(p["text"].lstrip()) for p in c["passages"]]
    keepc = np.zeros(len(s) + 1, dtype=bool)
    for k, c0, c1 in lab["spans"]:
        a_, b_ = p0[k] + c0 - lead[k], p0[k] + c1 - lead[k]
        keepc[max(a_, 0):max(b_, 0)] = True
    e = tk(s, return_offsets_mapping=True, truncation=True, max_length=A.max_len)
    y = ddp_fast.token_flags(keepc, e["offset_mapping"]) if vectorize else [float(keepc[a_:b_].any()) if b_ > a_ else 0.0 for a_, b_ in e["offset_mapping"]]
    hopc = np.zeros(len(s) + 1, dtype=bool)
    for k, c0, c1 in lab["spans"]:
        if c["passages"][k].get("group", -1) >= 1:
            hopc[max(p0[k] + c0 - lead[k], 0):max(p0[k] + c1 - lead[k], 0)] = True
    h = ddp_fast.token_flags(hopc, e["offset_mapping"]) if vectorize else [float(hopc[a_:b_].any()) if b_ > a_ else 0.0 for a_, b_ in e["offset_mapping"]]
    dec = 1 if c["allin"] == 1.0 else 0                   # 1 = ANSWER, 0 = SEARCH
    if vectorize: return s, e, y, dec, h
    return s, e, torch.tensor(y), dec, torch.tensor(h)


class Chopper(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(A.base, dtype=torch.bfloat16)
        H = self.enc.config.hidden_size
        self.keep = nn.Linear(H, 1); self.dec = nn.Linear(H, 2)
        self.rec = nn.Linear(1, H)                     # recycling: first-pass KEEP probability -> hidden-size offset, starts at zero
        nn.init.zeros_(self.rec.weight); nn.init.zeros_(self.rec.bias)

    def forward(self, ids, both=False, mask=None):
        if A.packed:
            h = packed.encode(self.enc, ids, mask).float()
            k, d = self.keep(h).squeeze(-1), self.dec(h[:, 0])
            if mask is not None:
                return k, d
            return (k[0], d[0], None) if both else (k[0], d[0])
        if mask is not None:
            h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state.float()
            return self.keep(h).squeeze(-1), self.dec(h[:, 0])
        if WIN:
            return self.win_forward(ids, both)
        if not A.recycle:
            h = self.enc(input_ids=ids).last_hidden_state[0].float()
            k, d = self.keep(h)[:, 0], self.dec(h[0])
            return (k, d, None) if both else (k, d)
        import transformers.models.modernbert.modeling_modernbert as MB
        e = self.enc; x = e.embeddings(input_ids=ids); pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        mk = {"config": e.config, "inputs_embeds": x, "attention_mask": None}
        am = {"full_attention": MB.create_bidirectional_mask(**mk), "sliding_attention": MB.create_bidirectional_sliding_window_mask(**mk)}
        pe = {t: e.rotary_emb(x, pos, t) for t in set(e.config.layer_types)}
        cut = len(e.layers) - A.recycle
        for i, L in enumerate(e.layers):
            if i == cut:
                x_cut = x
            x = L(x, attention_mask=am[L.attention_type], position_embeddings=pe[L.attention_type])
        k1 = self.keep(e.final_norm(x)[0].float())[:, 0]
        x = x_cut + self.rec(torch.sigmoid(k1).detach().unsqueeze(-1)).to(x_cut.dtype).unsqueeze(0)
        for L in e.layers[cut:]:
            x = L(x, attention_mask=am[L.attention_type], position_embeddings=pe[L.attention_type])
        h = e.final_norm(x)[0].float()
        k2, d = self.keep(h)[:, 0], self.dec(h[0])
        return (k2, d, k1) if both else (k2, d)

    def win_forward(self, ids, both=False):
        """2026-11-14 short-context bases (polish-roberta-large-v2, 512 positions): every window = <s> question </s> + a slice of the
        passages + </s>, slices overlap by --win-overlap tokens; KEEP logits averaged where windows overlap, question-token logits and
        the decision taken as the mean over windows. Returns logits for every token of the full (unwindowed) sequence."""
        x = ids[0]; n = len(x); sep = (x[1:] == tk.sep_token_id).nonzero()
        qe = int(sep[0]) + 1 if len(sep) else 1                       # index of the </s> closing the question
        head = x[:qe + 1]
        if len(head) > 160:                                          # long conversation tail: keep <s> + its last 158 tokens + </s>
            head = torch.cat([x[:1], x[qe - 158:qe + 1]])
        body = x[qe + 1:n - 1]; B = WIN - len(head) - 1; st = max(1, B - A.win_overlap)
        starts = list(range(0, max(1, len(body) - A.win_overlap), st)) or [0]
        wins = [torch.cat([head, body[s:s + B], x[n - 1:]]) for s in starts]
        L = max(len(w) for w in wins); pad = tk.pad_token_id
        I = torch.full((len(wins), L), pad, device=x.device); am = torch.zeros_like(I)
        for i, w in enumerate(wins):
            I[i, :len(w)] = w; am[i, :len(w)] = 1
        h = self.enc(input_ids=I, attention_mask=am).last_hidden_state.float()
        kw = self.keep(h)[..., 0]; d = self.dec(h[:, 0]).mean(0)
        k = torch.zeros(n, device=x.device); c = torch.zeros(n, device=x.device)
        k[:qe + 1] = kw[:, 0].mean(0).expand(qe + 1) if len(head) != qe + 1 else kw[:, :qe + 1].mean(0)
        c[:qe + 1] = 1
        for i, s in enumerate(starts):
            m = min(B, len(body) - s)
            k[qe + 1 + s:qe + 1 + s + m] += kw[i, len(head):len(head) + m]; c[qe + 1 + s:qe + 1 + s + m] += 1
        k = k / c.clamp(min=1)                                       # the final </s> keeps logit 0 (label is always 0)
        return (k, d, None) if both else (k, d)


_cfg = __import__("transformers").AutoConfig.from_pretrained(A.base)
WIN = (_cfg.max_position_embeddings - 2) if _cfg.max_position_embeddings <= 1024 else 0
if WIN and A.microbatch > 1: ap.error("Windowed encoders require microbatch 1")
M = Chopper().to(dev)
if (world > 1 or A.resume_every or A.benchmark) and _cfg.model_type == "modernbert":
    M.enc.config.reference_compile = A.compile
    log(f"ModernBERT compile={A.compile}, fast={A.fast}")
log(f"attention={M.enc.config._attn_implementation} options={perf_options.flags(A)}")
if A.packed:
    import packed
    if A.compile or A.gpu_mask or A.recycle or WIN:
        ap.error("Packed attention requires the standard eager mmBERT setup")
    packed.check(dev, _cfg.hidden_size // _cfg.num_attention_heads, _cfg.local_attention // 2)
    packed.verify_encoder(M.enc, dev)
    log("Packed attention passed dense output, gradient and encoder checks")
if A.gpu_mask:
    ddp_fast.use_gpu_masks(M.enc)
M.enc.gradient_checkpointing_enable() if hasattr(M.enc, "gradient_checkpointing_enable") else None
opt = torch.optim.AdamW([{"params": M.enc.parameters(), "lr": A.lr},
                         {"params": list(M.keep.parameters()) + list(M.dec.parameters()) + list(M.rec.parameters()), "lr": A.head_lr}], weight_decay=0.0, fused=True if A.fused_adamw else None)
TR, VA = [x for sp in A.train_splits.split(",") for x in load(sp)], load(A.val_split)
random.shuffle(TR)
if A.curriculum:                                      # phase A = broad / weaker labels, C = best labels (trained under the LR anneal)
    CUR = {k: [float(x) for x in v.split(",")] for k, v in (z.split(":") for z in A.curriculum.split(";") if z)}
    SPL = {}
    for sp in A.train_splits.split(","):
        for c, lab in load(sp):
            SPL.setdefault((c["dataset"], c["row"]), sp)
    PH = [[], [], []]
    for x in TR:
        w = CUR.get(SPL.get((x[0]["dataset"], x[0]["row"])), [1 / 3, 1 / 3, 1 / 3])
        PH[random.choices([0, 1, 2], weights=w)[0]].append(x)
    TR = PH[0] + PH[1] + PH[2]
    print(f"curriculum phases A/B/C: {len(PH[0])} / {len(PH[1])} / {len(PH[2])} rows", flush=True)
if A.smoke:
    TR, VA = TR[:A.smoke], VA[:max(6, A.smoke)]
pa = np.mean([c["allin"] == 1.0 for c, _ in TR]); W = torch.tensor([0.5 / max(1 - pa, 1e-3), 0.5 / max(pa, 1e-3)], device=dev, dtype=torch.float)
log(f"mmBERT chopper: {len(TR)} train / {len(VA)} val contexts | ANSWER share {pa:.2f} | lr {A.lr} head {A.head_lr} accum {A.accum} "
    f"max-len {A.max_len} | {sum(p.numel() for p in M.parameters()) / 1e6:.0f}M params")


def shape(q, gap, mn):
    q = q.copy()
    if gap:
        rr = runs(q)
        for (a0, b0), (a1, b1) in zip(rr, rr[1:]):
            if a1 - b0 <= gap:
                q[b0:a1] = True
    if mn > 1:
        for a0, b0 in runs(q):
            if b0 - a0 < mn:
                q[a0:b0] = False
    return q


def runs(m):
    """(start, end) of every run of True"""
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]])); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


@torch.no_grad()
def evaluate(step):
    M.eval(); TH = (0.3, 0.5, 0.7, 0.9); sw = {t: [0, 0, 0, 0] for t in TH}; R = {}; PRED = []
    for c, lab in VA:
        s, e, y, dec, _ = encode(c, lab)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kl, dl = M(torch.tensor([e["input_ids"]], device=dev))
        p = torch.sigmoid(kl.float()).cpu().numpy(); t_ = y.numpy() > 0; body = np.array([a_ >= len(f"Question: {c['question']}") for a_, _ in e["offset_mapping"]])
        r = R.setdefault(c["dataset"], {"tp": 0, "fp": 0, "fn": 0, "kept": 0, "tot": 0, "frag": 0, "ans": 0, "n": 0, "dok": [0, 0, 0, 0]})
        for th in TH:
            q = (p > th) & body; w = sw[th]
            w[0] += int((q & t_).sum()); w[1] += int((q & ~t_).sum()); w[2] += int((~q & t_).sum()); w[3] += int(q.sum())
        q = (p > A.pred_thr) & body
        if A.merge_gap or A.min_run > 1:               # decode-time span shaping (no retraining)
            q = shape(q, A.merge_gap, A.min_run) & body
        r["tp"] += int((q & t_).sum()); r["fp"] += int((q & ~t_).sum()); r["fn"] += int((~q & t_).sum())
        r["kept"] += int(q.sum()); r["tot"] += int(body.sum()); r["n"] += 1
        r["frag"] += int(q[0]) + int((q[1:] & ~q[:-1]).sum())
        cm = np.zeros(len(s) + 1, dtype=bool)          # kept characters → contiguous runs of the ORIGINAL text
        for (a_, b_), k in zip(e["offset_mapping"], q):
            if k:
                cm[a_:b_] = True
        cm[1:-1] |= cm[:-2] & cm[2:]                   # bridge single gaps (the space between two kept tokens)
        kept_txt = " | ".join(s[a_:b_] for a_, b_ in runs(cm))
        r["ans"] += int(c["answer"].lower() in kept_txt.lower())
        pd = int(dl.argmax()); r["dok"][2 * dec + pd] += 1          # [S→S, S→A, A→S, A→A]
        pspan = []                                     # kept character runs per passage (for the <search> step)
        try:
            p0 = [len(f"Question: {c['question']}")]
            for pp in c["passages"]:
                p0.append(p0[-1] + len(SEP) + len(pp["text"].strip()))
            for a_, b_ in runs(cm):
                k = max(0, int(np.searchsorted(np.array(p0[:-1]) + len(SEP), a_, side="right")) - 1)
                pspan.append([k, int(a_), int(b_), s[a_:b_]])
        except Exception as ex_:
            log(f"pred dump failed: {ex_!r}")
        PRED.append({"dataset": c["dataset"], "row": c["row"], "p_answer": float(torch.softmax(dl.float(), 0)[1]),
                     "decision_gold": dec, "fragments": pspan})
    out = {}
    for name, r in R.items():
        P = r["tp"] / max(1, r["tp"] + r["fp"]); Rc = r["tp"] / max(1, r["tp"] + r["fn"]); F1 = 2 * P * Rc / max(1e-9, P + Rc)
        d = r["dok"]; accS = d[0] / max(1, d[0] + d[1]); accA = d[3] / max(1, d[2] + d[3])
        log(f"EVAL step {step} | {name} ({r['n']} q) | KEEP P {P:.3f} R {Rc:.3f} F1 {F1:.3f} | kept {r['kept'] / max(1, r['tot']):.3f} "
            f"| fragments/q {r['frag'] / r['n']:.1f} tok/fragment {r['kept'] / max(1, r['frag']):.1f} | answer in kept {r['ans'] / r['n']:.2f} "
            f"| decision: SEARCH recall {accS:.2f} ({d[0] + d[1]}) ANSWER recall {accA:.2f} ({d[2] + d[3]})")
        out[name] = dict(P=P, R=Rc, F1=F1, ans=r["ans"] / r["n"], accS=accS, accA=accA)
    with open(os.path.join(A.out, "preds_val.jsonl"), "w") as f_:
        for x in PRED:
            f_.write(json.dumps(x, ensure_ascii=False) + "\n")
    log(f"EVAL step {step} | sweep " + " | ".join(f"p>{t}: P {w[0] / max(1, w[0] + w[1]):.2f} R {w[0] / max(1, w[0] + w[2]):.2f}" for t, w in sw.items()))
    M.train(); return out


if A.eval_only:
    ck = torch.load(A.eval_only, map_location="cpu", weights_only=False)
    M.enc.load_state_dict(ck["enc"]); M.keep.load_state_dict(ck["keep"]); M.dec.load_state_dict(ck["dec"])
    if "rec" in ck:
        M.rec.load_state_dict(ck["rec"]); A.recycle = ck["args"].get("recycle", 0)
    log(f"eval only: {A.eval_only} (step {ck['step']}) | KEEP threshold {A.pred_thr}")
    evaluate(f"{ck['step']} @p>{A.pred_thr}"); raise SystemExit
resume_path = Path(A.out) / "latest.pt"
resuming = A.resume_every and resume_path.is_file()
if A.init and not resuming:
    ck = torch.load(A.init, map_location="cpu", weights_only=False)
    M.enc.load_state_dict(ck["enc"]); M.keep.load_state_dict(ck["keep"]); M.dec.load_state_dict(ck["dec"])
    if "rec" in ck:
        M.rec.load_state_dict(ck["rec"])
    log(f"continuing from {A.init} (step {ck['step']}, splits {ck['args'].get('train_splits')})")
    del ck
model = M
if world > 1:
    M.rec.requires_grad_(False)  # unused without recycling
    if A.fast:
        embedding = ddp_fast.separate_embeddings(M)
    model = torch.nn.parallel.DistributedDataParallel(M, device_ids=[local], broadcast_buffers=False,
                                                     gradient_as_bucket_view=A.fast)
    if A.fast and "enc.embeddings.tok_embeddings.weight" not in model.parameters_to_ignore:
        raise RuntimeError("Embedding exclusion unsupported by this DDP build")
    torch.manual_seed(A.seed + rank)
log(f"GPUs={world}, microbatch={A.microbatch}, accumulation={A.accum}, global batch={world*A.microbatch*A.accum}")
hist = []; t0 = time.time(); win = []
M.train(); opt.zero_grad(set_to_none=True)
total = len(TR); stride = world * A.microbatch; batch = stride * A.accum; upd = math.ceil(total / batch)
log(f"Stage schedule: {upd} optimizer updates, {total} examples")
if A.benchmark and (A.benchmark + 5) * batch >= total:
    ap.error("Benchmark exceeds the available training rows")
start = 0
signature = ddp_state.signature(A, TR) if A.resume_every else None
tracker = None
if A.wandb and rank == 0:
    before_tracking = ddp_state.rng_state()
    tracker = ddp_state.tracking(A, total, upd)
    ddp_state.restore_rng(before_tracking)
if resuming:
    start, hist, win = ddp_state.load(resume_path, M, opt, signature, rank, world)
    log(f"Resumed {resume_path} after {start // batch} optimizer updates, {start}/{total} rows")
if world > 1:
    dist.barrier(device_ids=[local])
profile = None
if A.profile:
    from training_profile import Profile
    profile = Profile(Path(A.out) / "profile.txt")
t0 = time.time()
for index, active, step in batches(total, world, rank, start, A.microbatch):
    metrics = {}
    c, lab = TR[index]
    u = (step - 1) // batch
    if A.benchmark and step == 5 * batch + stride:
        torch.cuda.synchronize()
        if world > 1: dist.barrier(device_ids=[local])
        bench_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
    if profile: profile.begin(u, (step - stride) % batch == 0)
    f = min(1.0, (u + 1) / 50) * ((0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * u / upd))) if A.lr_shape == "cosine"
                                  else min(1.0, max(0.05, (upd - u) / max(1, A.anneal * upd))))
    opt.param_groups[0]["lr"] = A.lr * f; opt.param_groups[1]["lr"] = A.head_lr * f
    if A.microbatch > 1:
        rows = [encode(*row) for row in TR[index:index + A.microbatch]]
        if profile:
            profile.lengths([len(r[1]["input_ids"]) for r in rows])
            profile.mark("encode")
        ids, mask, y, dec, hw = microbatch.collate(rows, tk.pad_token_id, dev)
    else:
        s, e, y, dec, hw = encode(c, lab)
        if profile:
            profile.lengths([len(e["input_ids"])])
            profile.mark("encode")
        y = y.to(dev); hw = 1 + (A.hop_w - 1) * hw.to(dev)
        ids = torch.tensor([e["input_ids"]], device=dev)
    if profile: profile.mark("collate + transfer")
    if checkpoint_limit or A.fast:
        checkpoint = ids.numel() > checkpoint_limit
        if M.enc.is_gradient_checkpointing != checkpoint:
            if checkpoint:
                M.enc.gradient_checkpointing_enable()
            else:
                M.enc.gradient_checkpointing_disable()
        if A.fast and world > 1:
            shared = ddp_fast.shared_ids(ids, A.max_len * A.microbatch, world)
    if A.microbatch > 1:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kl, dl = model(ids, mask=mask)
        if profile: profile.mark("forward")
        lk, ld = microbatch.losses(kl, dl, mask, y, dec, hw, A.keep_w, A.hop_w)
        loss = (lk + ld).sum() / (A.microbatch * A.accum)
    else:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kl, dl, k1 = model(ids, both=True)
        if profile: profile.mark("forward")
        kl, dl = kl.float(), dl.float()

        def keep_loss(kx):
            b = F.binary_cross_entropy_with_logits(kx.float(), y, reduction="none")
            return A.keep_w * (b * hw)[y > 0].sum() / hw[y > 0].sum() + (1 - A.keep_w) * b[y == 0].mean() if (y > 0).any() else b.mean()
        lk = keep_loss(kl) + (A.rec_w1 * keep_loss(k1) if k1 is not None else 0)
        ld = F.cross_entropy(dl.unsqueeze(0), torch.tensor([dec], device=dev), weight=W)
        # DDP averages across all four ranks, including a short final batch.
        loss = (lk + ld) / A.accum
    if profile: profile.mark("loss")
    (loss if active else loss * 0).backward()
    if profile: profile.mark("backward")
    if A.fast and world > 1:
        verify = bool(A.benchmark or A.smoke) and u == 0
        ddp_fast.reduce_rows(embedding.grad, shared, world, verify=verify)
        if verify:
            log(f"Embedding reduction check passed, {shared.numel()} of {embedding.size(0)} rows")
    if A.microbatch > 1:
        if active:
            win.extend(microbatch.statistics(kl, mask, y, lk, ld))
    else:
        with torch.no_grad():                              # train-window KEEP quality at p>0.5 (chart: does it flatten?)
            q_ = kl.detach() > 0; t_ = y > 0
            tp_, fp_, fn_ = int((q_ & t_).sum()), int((q_ & ~t_).sum()), int((~q_ & t_).sum()); tn_ = int(len(y)) - tp_ - fp_ - fn_
        if active: win.append((lk.detach().item(), ld.detach().item(), len(e["input_ids"]), tp_, fp_, fn_, tn_))
    if profile: profile.mark("metrics")
    update_done = step % batch == 0 or step == total
    if update_done:
        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    if profile: profile.mark("clip + optimizer")
    if update_done and (step // 100 > (u * batch) // 100 or A.smoke or step == total):
        if world > 1:
            gathered = [None] * world
            dist.all_gather_object(gathered, win)
            w = np.array([row for rows in gathered for row in rows])
        else:
            w = np.array(win)
        win.clear()
        tp_, fp_, fn_, tn_ = w[:, 3].sum(), w[:, 4].sum(), w[:, 5].sum(), w[:, 6].sum()
        bal = 0.5 * (tp_ / max(1, tp_ + fn_) + tn_ / max(1, tn_ + fp_)); f1_ = 2 * tp_ / max(1, 2 * tp_ + fp_ + fn_)
        log(f"step {step}/{total} | keepL {w[:, 0].mean():.3f} decL {w[:, 1].mean():.3f} | train KEEP@0.5 bal-acc {bal:.3f} F1 {f1_:.3f} | len {w[:, 2].mean():.0f} | "
            f"{(time.time() - t0) / (step - start):.3f}s/example | peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB")
        if tracker is not None:
            metrics = {"train/keep_loss": w[:, 0].mean(), "train/decision_loss": w[:, 1].mean(),
                       "train/loss": w[:, :2].sum(axis=1).mean(), "train/keep_f1": f1_,
                       "train/balanced_accuracy": bal, "train/mean_length": w[:, 2].mean(),
                       "lr/encoder": A.lr * f, "lr/head": A.head_lr * f,
                       "train/rows_per_second": (step - start) / (time.time() - t0),
                       "gpu/rank0_peak_gib": torch.cuda.max_memory_allocated() / 2**30}
    if A.benchmark:
        if profile: profile.end(update_done)
        if step == (A.benchmark + 5) * batch:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - bench_start
            summary = torch.tensor([elapsed, torch.cuda.max_memory_allocated() / 2**30], device=dev)
            if world > 1: dist.all_reduce(summary, op=dist.ReduceOp.MAX)
            elapsed, peak = summary.tolist()
            if profile: profile.report(A.benchmark, log)
            label = "DIAGNOSTIC" if profile else "BENCH"
            log(f"{label} gpus={world} microbatch={A.microbatch} accum={A.accum} packed={A.packed} fast={A.fast} compile={A.compile} updates={A.benchmark} {elapsed/A.benchmark:.3f}s/update "
                f"{batch*A.benchmark/elapsed:.2f} rows/s peak={peak:.2f} GiB")
            if world > 1: dist.destroy_process_group()
            raise SystemExit
        continue
    evaluate_now = update_done and (step // A.eval_every > (u * batch) // A.eval_every or step == total)
    if evaluate_now and rank == 0:
        torch.save({"keep": M.keep.state_dict(), "dec": M.dec.state_dict(), "enc": M.enc.state_dict(), "rec": M.rec.state_dict(), "args": vars(A), "step": step},
                   os.path.join(A.out, "chopper.pt"))
        if not os.path.lexists(os.path.join(A.out, "reader.pt")):   # old name, for chains written before the rename
            os.symlink("chopper.pt", os.path.join(A.out, "reader.pt"))
        scores = evaluate(step)
        hist.append({"step": step, **scores})
        metrics.update({f"val/{name}/{key}": value for name, result in scores.items()
                        for key, value in result.items()})
        json.dump(hist, open(os.path.join(A.out, "evals.json"), "w"), indent=1)
    ddp_state.log_metrics(tracker, u + 1, step, metrics)
    if evaluate_now and world > 1:
        dist.barrier(device_ids=[local])
    if update_done and A.resume_every and (u + 1) % A.resume_every == 0 and step < total:
        ddp_state.save(resume_path, M, opt, signature, step, u + 1, hist, win)
        log(f"Saved {resume_path} after {u + 1} optimizer updates, {step}/{total} rows")
        if A.stop_after_save:
            if tracker is not None:
                tracker.finish()
            if world > 1: dist.destroy_process_group()
            raise SystemExit
if tracker is not None:
    tracker.finish()
log("MM TRAIN DONE")
if world > 1:
    dist.destroy_process_group()
