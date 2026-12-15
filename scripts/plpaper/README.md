# Polish chopper paper: experiment scripts

Scripts for the experiments of the Polish chopper paper (SlavicNLP 2027 submission). They are run on one RTX 3090. The data is on Hugging Face, in
[`wiiiktor/chopper_demo`](https://huggingface.co/datasets/wiiiktor/chopper_demo), folder `polish/`. Paths in the scripts point to the
author's disks: change them to your copy.

| script | what it measures | result |
|---|---|---|
| `rank_agg.py` | Is the passage score (mean p(KEEP) of the 16 most confident tokens) sound? It compares aggregations (max, top-k means, mean, sum, kept tokens) on the Polish validation pools, checks length bias, and compares trained ranking heads on pooled states. `LOSS=ranknet` gives pairwise heads instead of listwise ones. | `results/rank_agg.json`, `results/rank_agg_ranknet.json` |
| `latency_chopper.py` | chopper time per pool, GPU (all 856 pools) and CPU (8 threads, 40 pools) | `results/latency_chopper.json` |
| `latency_qwen.py` | Qwen3-14B-AWQ in vLLM, prefix caching off: time to first token, full answer at batch 1, and throughput for all 856 questions, from all passages vs from chops | `results/latency_qwen.json` |
| `judge_vs_lex.py` | the LLM judge (gpt-5.6-luna, prompt in `../judge_mh_luna.py`) against a rule-based stem match on the 856 questions | `results/plpaper_judge_lex.json` |
| `prune_pl.py` + `../rr/compare_pruners_theirs.py` (`EXTRA_METHODS=chopperpl_sent,chopperpl+t_sent`) | the Polish chopper on XProvence's released MKQA-pl and xPQA-pl runs | `results/xprovence_polish_sets.json` |

Answers on the 856 questions come from `../hopstudy/qwen_answer.py`. The judged answers of every model are in
`polish/eval/answers_judged.jsonl` on Hugging Face.
