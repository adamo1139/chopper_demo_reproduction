#!/usr/bin/env python3
"""2026-12-15, Polish paper: chopper cost per question on the 856 Polish questions (16 snippets each): GPU bf16 and CPU fp32.
usage: latency_chopper.py <out json>"""
import json, statistics, sys, time, torch
sys.path.insert(0, "/home/wii/Projects/certain/release/integrations/chopper-rag")
from chopper_rag.core import Chopper
rows = [json.loads(l) for l in open("/media/wii/bigdata/rr/plopi/qwen/ctx_hs.jsonl")]
res = {}
for dev, n in (("cuda", len(rows)), ("cpu", 40)):
    m = Chopper.from_pretrained(variant="plmodernbert-base", device=dev)
    if dev == "cpu":
        torch.set_num_threads(8)
    for r in rows[:3]:
        m.run(r["question"], [p["text"] for p in r["passages"]])
    ts, ntok = [], []
    for r in rows[:n]:
        ps = [p["text"] for p in r["passages"]]
        if dev == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); m.run(r["question"], ps)
        if dev == "cuda": torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
        ntok.append(len(m.tokenizer("Question: " + r["question"] + "".join(m.sep + p for p in ps))["input_ids"]))
    res[dev] = {"n": n, "mean_s": statistics.mean(ts), "median_s": statistics.median(ts), "p90_s": sorted(ts)[int(0.9 * n)],
                "chopper_input_tokens_mean": statistics.mean(ntok)}
    print(dev, res[dev], flush=True)
    del m; torch.cuda.empty_cache()
json.dump(res, open(sys.argv[1], "w"), indent=1)
