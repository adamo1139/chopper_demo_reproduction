"""per-query score of released chopper-0.31B on RuBQReranking, flagged (adamo1139 matches.csv) vs rest + random-subset null.
usage: python rubq_contam_check.py <matches.csv from adamo1139/exploratory_contamination_check docs/rubq> <RuBQReranking_predictions.json>"""
import csv, json, glob, random, statistics as st, sys
import mteb
P = sys.argv[2]
pred = json.load(open(P))["default"]["test"]
t = mteb.get_task("RuBQReranking"); t.load_data()
ds = t.dataset
def find_qrels(d):
    if isinstance(d, dict):
        for k, v in d.items():
            if k in ("relevant_docs", "qrels"): return v
            r = find_qrels(v)
            if r is not None: return r
    return None
qrels = ds["default"]["test"]["relevant_docs"]
def ap(scores, rel):
    ranked = sorted(scores, key=lambda d: -scores[d]); h = 0; s = 0.0
    for i, d in enumerate(ranked, 1):
        if rel.get(d, 0) > 0: h += 1; s += h / i
    n = sum(1 for v in rel.values() if v > 0); return s / n if n else 0.0
def rr1(scores, rel):
    ranked = sorted(scores, key=lambda d: -scores[d])
    for i, d in enumerate(ranked, 1):
        if rel.get(d, 0) > 0: return 1 / i
    return 0.0
q = {k: (ap(v, qrels[k]), rr1(v, qrels[k])) for k, v in pred.items() if k in qrels}
rows = list(csv.DictReader(open(sys.argv[1])))
allf = {r["query_id"].split("/")[-1] for r in rows}
eq = {r["query_id"].split("/")[-1] for r in rows if r["screen"] == "Equivalent"}
print("queries scored", len(q), "flagged", len(allf & q.keys()), "equivalent", len(eq & q.keys()))
m = lambda S, j=0: st.mean(q[k][j] for k in S)
ALL = set(q); print(f"all MAP {m(ALL):.4f} MRR {m(ALL,1):.4f}")
for name, S in (("flagged139", allf & ALL), ("equivalent89", eq & ALL)):
    rest = ALL - S
    null = sorted(m(random.Random(i).sample(sorted(ALL), len(S))) for i in range(5000))
    p = sum(x >= m(S) for x in null) / len(null)
    print(f"{name}: n={len(S)} MAP {m(S):.4f} MRR {m(S,1):.4f} | rest MAP {m(rest):.4f} MRR {m(rest,1):.4f} | all-without MAP {m(rest):.4f} | null median {null[2500]:.4f} p(null>=flagged) {p:.2f}")
