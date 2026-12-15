#!/usr/bin/env python3
"""2026-12-15, Polish paper: the released POLISH chopper (pl-ModernBERT-base, variant plmodernbert-base) on the Polish sets of the
XProvence benchmark (MKQA pl, XPQA pl), as extra methods for scripts/rr/compare_pruners_theirs.py gen/score
(EXTRA_METHODS=chopperpl_sent,chopperpl+t_sent). Same handling as its chopper_sent / chopper+t_sent arms; other sets get docs=None (skipped)."""
import json, os, sys, time
from collections import defaultdict
sys.path.insert(0, "/home/wii/Projects/certain/release/integrations/chopper-rag")
from chopper_rag.core import Chopper
D = "/media/wii/bigdata/pruners_theirs"; WIKI = ("mkqa", "tydi")
R = [json.loads(l) for l in open(f"{D}/sets.jsonl")]
ch = Chopper.from_pretrained(variant="plmodernbert-base", device="cuda"); ch.snap = "sentence"
title = lambda d: (d[:d.find(". ") + 1] if 0 < d.find(". ") < 200 else "")
A, B = [], []; t = time.time(); n = 0
for r in R:
    if not r["set"].endswith("_pl"):
        A.append(None); B.append(None); continue
    o = ch.run(r["question"], r["docs"]); n += 1
    per = defaultdict(list)
    for c in o.chops:
        per[c.passage_index].append(c.text)
    a = [" … ".join(per[i]) for i in range(len(r["docs"]))]
    A.append(a)
    B.append([(title(d) + " " + x).strip() if x and r["set"].startswith(WIKI) and not x.startswith(title(d)[:-1] or "\0") else x
              for d, x in zip(r["docs"], a)])
for name, C in (("chopperpl_sent", A), ("chopperpl+t_sent", B)):
    with open(f"{D}/ctx_{name}.jsonl", "w") as f:
        for r, c in zip(R, C):
            f.write(json.dumps({"qid": r["qid"], "set": r["set"], "docs": c}, ensure_ascii=False) + "\n")
print(f"PRUNE_PL done: {n} Polish rows, {(time.time() - t) / max(n, 1):.3f} s/query", flush=True)
