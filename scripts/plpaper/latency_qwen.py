#!/usr/bin/env python3
"""2026-12-15, Polish paper: answer-model cost of the full context vs the chops, Qwen3-14B-AWQ in vLLM on one RTX 3090.
Same prompts as the accuracy runs (scripts/hopstudy/qwen_answer.py, no thinking). Prefix caching OFF.
(a) single-request latency, batch 1, first N questions: time to first token (max_tokens=1) and full answer (max_tokens=64, greedy);
(b) batched throughput: all 856 prompts in one call.
usage: latency_qwen.py <qwen dir with st_<arm>.jsonl> <out json> arm ...   (env N=200)"""
import json, os, statistics, sys, time
from vllm import LLM, SamplingParams
HD, OUT, ARMS = sys.argv[1], sys.argv[2], sys.argv[3:]; N = int(os.environ.get("N", "200"))
INS = ("Answer the question using ONLY the notes. Reply with just the answer (a name, date, number or short phrase). "
       "If the notes do not contain enough to answer, reply exactly: not in notes.\n\n")
llm = LLM(model="Qwen/Qwen3-14B-AWQ", max_model_len=16384, gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.85")), seed=0,
          enable_prefix_caching=False)
one, full = SamplingParams(temperature=0, max_tokens=1), SamplingParams(temperature=0, max_tokens=64)
kw = dict(use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
res = {}
for arm in ARMS:
    msgs = [[{"role": "user", "content": INS + json.loads(l)["messages"][0]["content"]}] for l in open(f"{HD}/st_{arm}.jsonl")]
    llm.chat(msgs[:4], full, **kw)                                  # warm-up
    ttft, lat, ptok, otok = [], [], [], []
    for m in msgs[:N]:
        t = time.perf_counter(); o = llm.chat([m], one, **kw); ttft.append(time.perf_counter() - t)
        t = time.perf_counter(); o = llm.chat([m], full, **kw); lat.append(time.perf_counter() - t)
        ptok.append(len(o[0].prompt_token_ids)); otok.append(len(o[0].outputs[0].token_ids))
    t = time.perf_counter(); outs = llm.chat(msgs, full, **kw); tb = time.perf_counter() - t
    res[arm] = {"n_single": len(ttft), "prompt_tokens_mean": statistics.mean(ptok), "output_tokens_mean": statistics.mean(otok),
                "ttft_mean_s": statistics.mean(ttft), "ttft_median_s": statistics.median(ttft),
                "latency_mean_s": statistics.mean(lat), "latency_median_s": statistics.median(lat),
                "batch_all_s": tb, "batch_n": len(msgs), "batch_q_per_s": len(msgs) / tb,
                "batch_prompt_tokens_total": sum(len(o.prompt_token_ids) for o in outs)}
    print(arm, res[arm], flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
print("LATENCY DONE", flush=True)
sys.stdout.flush(); os._exit(0)
