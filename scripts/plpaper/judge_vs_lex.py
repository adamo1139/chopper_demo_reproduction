"""Polish chopper paper, judge validation (Table 2): compares the gpt-5.6-luna verdicts ("ok") on the 856 Polish questions with a
rule-based stem match: the answer counts as correct when >= 50% of the reference's content words (stopwords removed, a crude
prefix stem: drop the last 3 letters of words longer than 4) appear in the prediction. Prints agreement, Cohen's kappa and both
accuracies per arm.  usage: judge_vs_lex.py <qwen dir with rows.json + qwen_answers_*.jsonl> [out.json]"""
import collections, json, random, re, sys

D = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else None
R = {r["row"]: r for r in json.load(open(f"{D}/rows.json"))}
STOP = set("w we z ze na do o a i oraz że się to jest jak co czy kto który która które jaki jaka jakie od po przez dla nie tak r roku rok "
           "jego jej ich swojego swojej".split())


def toks(s): return re.findall(r"\w+", s.lower())
def stem(w): return w[:max(4, len(w) - 3)] if len(w) > 4 else w


def rec(pred, g):
    gt = [w for w in toks(g) if w not in STOP] or toks(g)
    ps = {stem(w) for w in toks(pred)}
    return sum(stem(t) in ps for t in gt) / len(gt) if gt else 0


def lex(pred, golds):
    if not toks(pred) or pred.lower().startswith("not in notes"):
        return False
    return max(rec(pred, g) for g in golds) >= 0.5


seen, arms = set(), collections.defaultdict(list)
for f in ["qwen_answers_nothink.jsonl", "qwen_answers_plmb5.jsonl", "qwen_answers_mmbpl5.jsonl", "qwen_answers_plmbl5.jsonl", "qwen_answers_prb8k5.jsonl"]:
    for l in open(f"{D}/{f}"):
        x = json.loads(l); k = (x["arm"], x["row"])
        if k in seen:
            continue
        seen.add(k); r = R[x["row"]]; x["lex"] = lex(x["pred"] or "", [r["a"]] + r.get("aliases", [])); arms[x["arm"]].append(x)
allx = [x for a in arms.values() for x in a]
po = sum(x["ok"] == x["lex"] for x in allx) / len(allx); pj = sum(x["ok"] for x in allx) / len(allx); pl = sum(x["lex"] for x in allx) / len(allx)
pe = pj * pl + (1 - pj) * (1 - pl)
print("agreement", round(po, 3), "kappa", round((po - pe) / (1 - pe), 3))
out = {}
for a, v in arms.items():
    out[a] = (round(sum(x["ok"] for x in v) / len(v), 3), round(sum(x["lex"] for x in v) / len(v), 3)); print(f"{a:8s} judge {out[a][0]} lexical {out[a][1]}")
if OUT:
    json.dump({"agreement": po, "kappa": (po - pe) / (1 - pe), "arms": out}, open(OUT, "w"))
random.seed(2)
for x in random.sample([x for x in allx if x["ok"] != x["lex"]], 10):
    r = R[x["row"]]; print(x["ok"], x["lex"], "|", r["q"][:60], "| gold:", r["a"][:50], "| pred:", (x["pred"] or "")[:50])
