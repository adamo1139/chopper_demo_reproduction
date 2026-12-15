<p align="center">
  <a href="https://youtu.be/KMvmdXCEOJU"><img src="../media/youtube_cover_v17.jpg" width="100%" alt="LLMs need a Chopper: watch the video"></a><br>
  <a href="#quick-start"><img src="../media/choice_universal_v6.png" width="49%" alt="Option 1, universal chopper: a small separate model (mmBERT-base 0.31B or mmBERT-small 0.14B), text in and text out, works with any answering model. Links to the quick start."></a>
  <a href="#a-host-with-latent-attention-minicpm3-4b"><img src="../media/choice_integrated_v8.png" width="49%" alt="Option 2, integrated chopper: a 20% slice of MiniCPM3-4B itself, no second model, reads the model's own cache of the whole session. Pretraining LLMs? Let's build it together. Links to how it works."></a>
</p>

<p align="center"><em>70-second video: <a href="https://youtu.be/KMvmdXCEOJU">youtu.be/KMvmdXCEOJU</a> · also in this repo as <a href="../media/chopper.mp4">media/chopper.mp4</a></em></p>


> **Note.** Every quality number in this document (F1, recall, answer accuracy, nDCG) was measured on raw chops, without word or sentence snapping. Since `chopper-rag` 0.1.7 the package snaps chops to whole sentences by default; on the 8-language holdout this keeps ~4.1% of the text instead of 3.4% and gives char-level F1 0.433 vs 0.458 raw (word snapping alone: 0.458).

# Chopper: full technical details

> This is the long version: datasets, training, every result, the operator and the rewiring. The short overview is
> the [README](../README.md).

> **DRAFT 2026-11-11.** Sections marked ⏳ describe parts that are planned or still training. Every number in
> **Results** was measured; nothing in it is projected.

> 💡 **Affordable technology.** Everything in this repository was built and trained on **one 24 GB GPU** (an RTX 3090
> at home): the datasets, the 14B fragment labels, every chopper. No cloud, no cluster.

## Clean your RAG inputs from spam tokens, and save your long work session

**The problem.** Standard RAG (retrieval-augmented generation) pastes whole retrieved passages into the model's
context, and they stay there. Typically ~95% of those tokens are irrelevant to the question. After a few retrieval
rounds, a long work session is mostly retrieval spam:
- it uses up the context window;
- it slows every following token;
- it buries the conversation the user actually cares about.

So a long session that needs many RAG lookups is not practical today.

**The fix.**
1. A small **chopper** model reads the retrieved passages first and cuts out only the fragments that matter
   (~3 × 35 tokens out of ~3,000).
2. The main model's context is then **rolled back** to the end of the conversation (its KV cache is cropped). The raw
   passages never stay in it.
3. Only the clean fragments are added, and the model either **answers** or writes **one follow-up search question**.

The context grows by ~100 tokens per lookup instead of ~3,000, so a session can carry dozens of lookups.

Why it matters:
- **A clean, long-lived context.** After each lookup only the useful fragments stay in the session. Plain RAG cannot
  take passages back out once they are in the context; rollback can.
- **Less compute.** The expensive model prefills ~100 tokens instead of ~3,000 per retrieval step.
- **Multi-hop retrieval works.** A written follow-up question retrieves the second hop that the first search missed.
  On MuSiQue, all-hops coverage goes from .62 to .87.

---

## Contents
1. [How it works](#how-it-works)
2. [What is in this repository](#what-is-in-this-repository)
3. [Quick start](#quick-start)
4. [Datasets](#datasets)
5. [Models](#models)
6. [Training: hardware, time, memory](#training-hardware-time-memory) · [reproduce the released chopper](#reproduce-the-released-chopper)
7. [Results](#results)
8. [The operator: double prefill, chopping, rollback, answer or search](#the-operator)
9. [Rewiring a model into its own chopper](#rewiring)
10. [Further development](#further-development)
11. [Credits and licenses](#credits-and-licenses)
12. [For AI assistants: machine-readable summary](#for-ai-assistants)

---

## How it works

```
conversation tail + question
   │
   ├─► 1. RETRIEVE   Qwen3-Embedding-0.6B top-100 → bge-reranker-v2-m3 → top 16 passages      (text only)
   │
   ├─► 2. CHOP       the chopper reads question + 16 passages (twice, see "double prefill")
   │                 → a KEEP probability per token → fragments (~3 × 35 tokens)
   │
   ├─► 3. ROLL BACK  the answering model's cache is cut back to the end of the conversation; it prefills ONLY the fragments
   │
   └─► 4. DECIDE     the answering model writes   <answer>   or   [search] <follow-up question>
                       └─ on [search]: the follow-up question becomes the next query → steps 1–4 again
```

Three versions of the chopper:

| | 🟧 **universal chopper** (mmBERT) ✅ | 🟪 **integrated chopper** (a rewired slice) ✅ | 🟪 **chopper trained with the model** 🤝 |
|---|---|---|---|
| what it is | a separate encoder, fine-tuned: `jhu-clsp/mmBERT-base` (0.31B) or `jhu-clsp/mmBERT-small` (0.14B); 8k context, bidirectional | a ~20% **slice of an existing model's own weights**, cut out after training (rewired), + a small LoRA + KEEP head: MiniCPM3-4B, 8 of 40 heads + 960 of 6,400 MLP neurons per layer | a ~10% slice **trained together with the full model** from the start, with chopping as one of its training tasks |
| extra memory | 0.31B / 0.14B weights | 44.9M parameters (LoRA + KEEP head; no copy of the base weights) | ~15M: the slice is part of the model |
| reads the conversation | re-encodes what fits in its window | reads the model's **own cached keys/values**, so nothing is recomputed | the same: the model's own cache |
| works with | any answering model (text in, text out) | the model it was carved from | the model it was trained with |
| quality today | mmBERT-base is the best measured | **ties mmBERT-small** (see [Results 2](#2-the-chopper)) | not built yet: contact the repo owner ([wiiiktor](https://github.com/wiiiktor)) for cooperation |

> [!IMPORTANT]
> ## 🤝 Both choppers are only fine-tuned: trained for the job, they will be better
>
> Neither chopper here was trained for chopping from the start:
> - the **universal chopper** is mmBERT, a general-purpose encoder, fine-tuned for chopping;
> - the **integrated chopper** is a slice of MiniCPM3-4B, a model pretrained for chat, fine-tuned with a LoRA. Its
>   features were never shaped for cutting, so it needs 20% of the model's width (0.76B weights per token) to tie
>   mmBERT-small (0.14B).
>
> Trained from scratch for this purpose, both should be better. **The integrated chopper has the larger potential:**
> it reads the whole conversation straight from the model's own cache, which a separate encoder never sees. A slice
> trained **together with the full model** would have its features shaped for the job, should need only ~10% of the
> width, and would come **almost for free** (about 10% of the model's compute, no second model).
>
> That needs a pretraining run, which is beyond one GPU.
> **If you train models and want to build this, contact the repository owner
> ([wiiiktor](https://github.com/wiiiktor)) to cooperate on the project.**

---

## What is in this repository

Code lives here; weights and data live on Hugging Face (public): one model repo per chopper, [`wiiiktor/chopper_mmbert`](https://huggingface.co/wiiiktor/chopper_mmbert) (universal) and [`wiiiktor/chopper_minicpm3`](https://huggingface.co/wiiiktor/chopper_minicpm3) (integrated), plus the dataset repo [`wiiiktor/chopper_demo`](https://huggingface.co/datasets/wiiiktor/chopper_demo). The model repo `wiiiktor/chopper_demo` is now only an index pointing to the two.

| where | what |
|---|---|
| `scripts/data/` | builds the datasets: pools (`mm_dump_pools.py`, `wk_*.py`) → retrieval (`mm_contexts.py`) → 14B fragment labels (`mm_qwen_labels.py`) → follow-up questions (`mm_subq.py`) |
| `scripts/chopper/` | `mm_train.py`: trains and evaluates the mmBERT chopper |
| `scripts/rewire/` | the same steps for a host with grouped-query attention (Llama layout): `keeper_rewire.py`, `keeper_train.py`, `keeper_lib.py`. Kept for reference only: a slice of such a model reads just its own KV groups of the cache, which is why the integrated chopper uses latent attention (`scripts/mla/`) |
| `scripts/mla/` | the integrated chopper, for a host with latent attention (MiniCPM3-4B): `mla_lib.py` (the model in plain PyTorch, with a latent cache), `mla_rewire.py`, `mla_keeper_train.py` (train / `--eval-only` / `--sweep`), `mla_speed.py` (merged and compiled read paths), `mla_check_fp32.py` |
| `scripts/answer/` | training an answer-or-search LoRA for an answering model (`mm_qwen_answer.py`, any causal LM), forced follow-up questions, and the search loop |
| `scripts/plots/` | training curves (`plot_curves.py`) and the HTML chart page (`curves_page.py`) |
| `chains/` | the exact shell chains the results came from (they contain the original absolute paths) |
| `figures/` | the charts |
| 🤗 [`chopper_mmbert/mmbert-base/`](https://huggingface.co/wiiiktor/chopper_mmbert/tree/main/mmbert-base) | 🟧 **the universal chopper**: mmBERT-base, trained once on all 54,000 rows (datasets A and B mixed): `encoder/` (a normal Transformers model) + `heads.safetensors` (KEEP + ANSWER/SEARCH) |
| 🤗 [`chopper_mmbert/mmbert-small/`](https://huggingface.co/wiiiktor/chopper_mmbert/tree/main/mmbert-small) | the size-matched mmBERT-small chopper, same layout and data |
| 🤗 [`chopper_minicpm3`](https://huggingface.co/wiiiktor/chopper_minicpm3) | 🟪 **the integrated chopper**: the 20% slice of MiniCPM3-4B (8 of 40 heads + 960 of 6,400 MLP neurons per layer), first epoch over all 54k rows: `permutation.safetensors`, `chopper_lora.safetensors`, `keep_head.safetensors` (+ the `.pt` files `scripts/mla/` reads). The base model is the unmodified `openbmb/MiniCPM3-4B`: the permutation is applied at load |
| 🤗 [`wiiiktor/chopper_demo` (dataset)](https://huggingface.co/datasets/wiiiktor/chopper_demo) | all training data: dataset A (`benchmark_chains/`), dataset B (`wikipedia_chains/`), the rerank set (`rerank_set/`), the final mix (`final_mix/`) and the Polish rows (`polish/`) |
| `operator-for-llm-with-mmbert.py` | the full loop over **your documents** with the 🟧 universal (mmBERT) chopper and **any** Hugging Face causal LM you choose (`--model`): retrieve → chop → roll back → answer or search |
| `scripts/operator_common.py` | the operator's building blocks: corpus chunking, retrieval, the session cache with rollback, the answer loop |
| `requirements.txt` | Python packages for the operators |

`scripts/data/mm_dump_pools.py` builds the dataset A pools with the benchmark loaders of this project's larger
trainer, which is not part of this repository; the pools it wrote are in the dataset repo.

---

## Quick start

Run a work session over your own documents (a folder of `.txt` / `.md` files, or a `.jsonl` with `"title"` and
`"text"`). The weights download from Hugging Face on first use.

```bash
pip install -r requirements.txt

# the universal (mmBERT) chopper + any Hugging Face causal LM as the answering model
python operator-for-llm-with-mmbert.py --docs my_docs/ --model <hf model id> \
       --ask "Who founded the company that distributed the film UHF?"

# the integrated chopper (the MiniCPM3-4B slice) has no operator yet ⏳

# without --ask: an interactive session; after each answer it prints how many tokens the session holds
# and how many plain RAG would have added
```

The research scripts behind every number in this README:

```bash
# 1. chop: evaluate the mmBERT chopper on the validation contexts
python scripts/chopper/mm_train.py <data dir> <out dir> --eval-only chopper.pt \
       --pred-thr 0.8 --merge-gap 5 --min-run 4

# 2. rewire MiniCPM3-4B (checks that its outputs are unchanged) and train its 20% chopper on all 54k rows
python scripts/mla/mla_rewire.py <MiniCPM3-4B dir> <calib contexts.jsonl> <probe contexts.jsonl> perms_minicpm3.pt
python scripts/mla/mla_keeper_train.py <data dir> perms_minicpm3.pt <out dir> --frac 0.2 --lr 1.5e-4 \
       --train-splits train,train2,train3,wtrain --eval-every 4500

# 3. or use the trained one (files from wiiiktor/chopper_minicpm3): evaluate at several thresholds, time the read paths
python scripts/mla/mla_keeper_train.py <data dir> perms_minicpm3.pt <out dir> --frac 0.2 --eval-only keeper.pt \
       --sweep 0.7,0.85
python scripts/mla/mla_speed.py perms_minicpm3.pt keeper.pt <contexts.jsonl> --n 40
```

---

## Datasets

### A. Benchmark chains (MuSiQue, HotpotQA, TriviaQA)

| | MuSiQue | HotpotQA | TriviaQA | total |
|---|---|---|---|---|
| training questions (all labelled) | 9,600 | 8,400 | 9,000 | **27,000** |
| validation (eval only) | 100 | 100 | 100 | 300 |

> ⚠️ These are **benchmark** datasets. Only their train splits are used for training and the validation rows are
> never trained on. Even so, a model trained on them should not be reported as zero-shot on those benchmarks.
> Dataset B exists for this reason.

Each training row contains:

| field | content | built by |
|---|---|---|
| `question`, `answer` | from the source dataset | — |
| `passages` | top 16 out of a pool of ~100+ distractor passages, each with its gold hop index or −1 | `mm_dump_pools.py`, `mm_contexts.py` |
| `allin` | 1 if every hop's gold passage is among the 16 (target **answer**), else 0 (target **search**) | `mm_contexts.py` |
| `spans` | fragment labels as character spans `[passage, start, end]` | `mm_qwen_labels.py` (Qwen3-14B-AWQ) |
| `subq` | the follow-up question for rows with a missing hop | `mm_subq.py` (Qwen3-14B-AWQ) |

**How the fragment labels are made.** Qwen3-14B-AWQ sees the question, **the gold answer** and the 16 passages. It
writes the reasoning chain as short steps and quotes, word for word, the shortest fragment behind each step. Those
quotes are located back in the text as character spans. 1.4% of the quotes cannot be located and are dropped.

> ⚠️ Because the labeller sees the answer, its fragments are an **upper bound**. Never use them as the chopper's
> output at evaluation time. The follow-up questions are written **without** the answer.

### B. Wikipedia chains (benchmark-free)

✅ Finished 2026-10-31, in the dataset repo under `wikipedia_chains/`: 18,000 2-hop + 9,000 1-hop training rows
with 14B fragment labels and 1,164 follow-up questions, and 300 validation rows (200 2-hop + 100 1-hop).

27,000 training rows (18,000 2-hop + 9,000 1-hop, the same 2 : 1 mix as dataset A) and 300 validation rows, built
from English Wikipedia (`wikimedia/wikipedia`, 2023-11-01 dump) with no benchmark question anywhere in the loop.

1. **Bridges** (`wk_chains.py`, CPU, ~20 min). The dump has no hyperlinks, so a bridge is an exact mention of another
   article's title in one of the first three paragraphs of article A. Mentions that are part of a longer name
   ("James Earl" inside "James Earl Jones"), dates, and single common words ("College", "August") are skipped.
   Each article B can be a bridge at most 15 times, so "United States" cannot dominate.
2. **Questions** (`wk_gen.py`, Qwen3-14B-AWQ). 2-hop: the answer is a short fact copied from B, and B is described only
   through A ("the label that released …"). 1-hop: a quiz question about one paragraph that makes sense on its own.
3. **Filter** (`wk_judge.py`). Rules reject a question if:
   - the answer leaks into A or into the question;
   - the question names B;
   - the answer is not in its passage;
   - the question says "the passage".

   Then Qwen3-4B must find the answer from the gold passages. Questions it can answer with no passage are counted,
   not removed.
4. **Pools** (`wk_pools.py`). 1,000 chunks per question:
   - the gold paragraphs;
   - hard negatives: the other paragraphs of A and B, and of up to 8 other articles A mentions;
   - random article leads as filler.

   The pools are in the dataset A format, so retrieval, the 14B fragment labels and the follow-up questions run
   unchanged (`mm_contexts.py`, `mm_qwen_labels.py`, `mm_subq.py`).

The whole chain is `wiki_chain.sh`. It generates in rounds of 20,000 2-hop and 6,000 1-hop candidates until the
quotas are filled, so the acceptance rate is measured on the way.

Measured acceptance (Qwen3-14B questions, Qwen3-4B filter), rounds 1 and 2: **2-hop 40.5% / 40.6%, 1-hop 79.0% /
80.2%**. Of the accepted questions, Qwen3-4B answers only **7–9% with no passage**, so retrieval is needed for
nearly all of them. Three rounds fill
the quotas (~2 h per round).

Time on one RTX 3090: questions ~6 h (3 rounds); retrieval ~4 h; 14B labels ~10 h (≈ 2,600 questions/h); follow-up
questions ~1 h. That is **~21 h for 27,000 rows**.

Planned later: 3-hop chains (A → B → C).

### C. Final mix

102,654 training rows in one shuffled mix: MuSiQue 1–4 hop questions labelled by Claude Opus 5.5 (on MuSiQue's own
paragraphs and on retrieved pools), HotpotQA and 2WikiMultiHopQA with human supporting facts, MuSiQue unanswerable
questions, the 8-language rerank pools ([§5](#5-rerank-pilot-8-languages-business-documents-no-answer-here)), QASPER
(scientific papers), Multi-Session Chat and WildChat conversations. Files and per-source counts: the `final_mix/` folder
of 🤗 [`wiiiktor/chopper_demo`](https://huggingface.co/datasets/wiiiktor/chopper_demo). A curriculum (noisier sources
first) tied the flat mix, so the flat mix is the one released.

### D. Polish data

| data | rows | source and how it was made | used for | license |
|---|---|---|---|---|
| PoQuAD train / validation | 12,000 train; validation held out | Tuora et al., 2022 (IPI PAN), Polish SQuAD-style QA; passages packed into retrieval-like pools | Polish stage (train); `plpqval` KEEP F1 | CC BY 4.0 |
| PolQA train / validation | 3,652 train; validation held out | Rybak et al., 2024 (IPI PAN), open-domain Polish QA with retrieved passages | Polish stage (train); `plqaval` KEEP F1 | CC BY-SA 4.0 |
| 856 Polish evaluation questions | 856 | held-out PoQuAD + PolQA questions (356 PoQuAD dev, 500 PolQA test), 16 snippets each; on 🤗 `polish/eval/` with every model's judged Qwen3-14B answers | Qwen3-14B accuracy from chops vs all snippets ([`scripts/plpaper/`](../scripts/plpaper)) | as PoQuAD / PolQA |
| Polish 2-hop evaluation set | 100 | the 100 two-hop MuSiQue dev questions of the hop study ([§7](#7-multi-hop-where-answers-get-lost)) with their 20 paragraphs, question, answer and aliases translated to Polish by GPT-6 Luna (~$0.24) | Polish multi-hop check; the 20 examples of the [Polish demo](https://huggingface.co/spaces/wiiiktor/chopper-pl); on 🤗 `polish/eval/pl2hop/` with judged answers | CC BY 4.0 (from MuSiQue) |
| Polish multi-hop training set | 12,753 | MuSiQue train 1–4 hop rows with Claude Opus 5.5 span labels, translated by GPT-6 Luna (~$32); each labelled span is wrapped in ⟦…⟧ markers before translation and recovered after it (rows that lose a marker are dropped, ~0.6%); 1,091 rows sharing a paragraph with the 100 evaluation questions removed | Polish multi-hop stage (stage 5) of every model in [`wiiiktor/chopper-pl`](https://huggingface.co/wiiiktor/chopper-pl); on 🤗 `polish/stage5/` (12,602 rows after fitting, with the 5,000 English and 6,000 PoQuAD replay rows of the stage) | CC BY 4.0 (from MuSiQue) |
| MAUPQA | not used yet | IPI PAN, 28 Polish QA/retrieval sets, downloaded for a larger Polish set; its 1z10, czy-wiesz-v2, gpt3.5-wiki and poquad subsets are PIRB *evaluation* tasks and must stay out of training if PIRB is ever reported | planned | CC BY-SA 4.0 |

All Polish rows are fitted to each Polish base's tokenizer like the rest of the mix ([above](#polish-bases-fitting-the-data-to-the-tokenizer)).

---

## Models

| model | base | trainable | trained on | status |
|---|---|---|---|---|
| 🟧 **universal chopper: mmBERT-base** | `jhu-clsp/mmBERT-base` (0.31B) | all weights + KEEP head + decision head | the 54,000 rows of datasets A and B, then the 102,654-row final mix ([C](#c-final-mix)), one epoch each | ✅ on HF (final mix 5 h 50 min, 3090) |
| universal chopper: mmBERT-small | `jhu-clsp/mmBERT-small` (0.14B) | same | the 54,000 rows of datasets A and B, then the final mix | ✅ on HF (final mix 4 h 15 min); Qwen3-14B 4-hop 23 vs base 29 |
| universal chopper, Polish: mmBERT-base-pl / mmBERT-small-pl | the two above | same | + 15,652 Polish rows (PoQuAD, PolQA) mixed with 15,935 rows of the final mix | ✅ on HF (base 2 h 40 min, small 1 h 40 min); Qwen3-14B on 856 Polish questions: 85.6% / 84.1% from chops vs 85.2% from all snippets |
| universal chopper, Polish bases (suggested by the OPI PIB AI Lab) | [`OPI-PIB/pl-ModernBERT-base`](https://huggingface.co/OPI-PIB/pl-ModernBERT-base) (0.15B, 8k context, Apache 2.0); [`sdadas/polish-roberta-base-8k`](https://huggingface.co/sdadas/polish-roberta-base-8k) (0.18B, 8k context, Apache 2.0) | same | the full recipe from scratch: datasets A and B, rerank set, final mix, then the Polish rows, each fitted to the base's tokenizer ([below](#polish-bases-fitting-the-data-to-the-tokenizer)) | pl-ModernBERT-base ✅ stages 1–4 + Polish multi-hop stage, 16 Nov, released as `plmodernbert-base/` ([results](#polish-bases-results)); polish-roberta-base-8k queued after the bge chopper and the side slice |
| 🟪 **integrated chopper, 20% width** | `openbmb/MiniCPM3-4B` (MLA), 8 of 40 heads + 960 of 6,400 neurons per layer | LoRA r32 + KEEP head (44.9M) | all 54k mixed, one epoch | ✅ on HF (27 h at 1.8 s/step, 11.7 GiB); a second epoch (lr 5e-5, new order) ties it, not uploaded |
| integrated choppers, other models | other latent-attention (MLA) models | LoRA + KEEP head | datasets from this repo and/or your data | 🛠️ `scripts/mla/` rewires the model and trains its chopper |
| **answerer** (answer or `[search] <question>`) for the integrated chopper | `openbmb/MiniCPM3-4B` | LoRA r32 | 27k rows of dataset A; two arms: notes = the integrated chopper's own fragments, or the Qwen3-14B labeller's | ✅ both on 🤗 [`chopper_minicpm3/answerer/`](https://huggingface.co/wiiiktor/chopper_minicpm3/tree/main/answerer): `chopper-notes/`, `clean-notes/` |

### Polish bases: fitting the data to the tokenizer

The training mix was built for mmBERT, whose tokenizer covers 1,800+ languages. A Polish base reads the same rows
through a much narrower vocabulary, and that broke two things (measured on samples of the stage-2 rerank set):

| problem | mmBERT | pl-ModernBERT-base |
|---|---|---|
| Japanese / Chinese text: share of characters under `<unk>` tokens (19.6% of the rerank rows) | ~0 | **0.83 / 0.77**: `法輪大法を始めてから…` becomes `['▁', '<unk>', '?']` |
| rows longer than the 8,192-token input, cut at the end | 2.4% | **38.5%** (German, French, Spanish and Portuguese take ~10,000 tokens per row) |
| rows labelled ANSWER whose evidence was entirely in the cut-off part | 0.1% | **4.1%**: the model is taught "the answer is here" without seeing it |

`polish-roberta-base-8k` has the same `<unk>` problem. French or Portuguese accents are also `<unk>` in both
(`café` -> `ca f <unk>`), but that is ~5% of the characters and the text stays readable, so those rows are kept.

The first pl-ModernBERT run (stage 2 stopped at step ~20,000, where it trailed mmBERT by ~0.05 KEEP F1 on training
batches) was restarted with every training split fitted per tokenizer by
[`scripts/chopper/fit_splits.py`](../scripts/chopper/fit_splits.py):

1. drop a row when more than 30% of its characters fall under `<unk>` (only Japanese and Chinese rows reach that);
2. if a row does not fit 8,192 tokens, drop passages **without** label spans from the end until it fits, so every
   labelled passage, and with it the ANSWER / SEARCH label, stays valid; drop the row if the labelled passages alone
   do not fit (9 of 54,923 rows).

| split (pl-ModernBERT-base) | rows before | rows after | trimmed | dropped (`<unk>`) |
|---|---|---|---|---|
| stage 1, datasets A and B | 54,000 | 54,000 | 9 | 0 |
| stage 2, rerank set | 54,923 | 44,147 | 19,964 | 10,767 |
| stage 3, final mix (all 10 parts) | 102,654 | 98,282 | 8,053 | 4,369 |
| stage 4, Polish replay | 15,935 | 15,311 | 1,230 | 623 |

The Polish rows (PoQuAD, PolQA) fit unchanged. Stage 1 data was effectively unchanged, so its checkpoint was kept.
Validation and test splits are not modified, so results stay comparable with mmBERT-base-pl. A check on 1,500 fitted
rows: none longer than 8,192 tokens, label spans and ANSWER / SEARCH labels identical to the originals.

### Polish bases: results

pl-ModernBERT-base after the full recipe (stages 1–4), then after the Polish multi-hop stage (stage 5, 16 Nov: 12,602 Polish
multi-hop rows from translated MuSiQue + 6,000 PoQuAD + 3,652 PolQA replay + 5,000 English multi-hop rows, one epoch,
flat-anneal), against the released mmBERT-base-pl, on the same held-out data. Stage 5 is released as `plmodernbert-base/`
(chopper-rag ≥ 0.1.9: the Polish default `variant="base-pl"`, also `"plmodernbert-base"`; the previous `base-pl` is `"mmbert-base-pl"`; ONNX in `onnx/plmodernbert-base/`; it runs the [Polish demo](https://huggingface.co/spaces/wiiiktor/chopper-pl)).

| | pl-ModernBERT-base, stage 5 (released) | pl-ModernBERT-base, stage 4 | mmBERT-base-pl |
|---|---|---|---|
| KEEP F1, PoQuAD validation (plpqval) | **0.694** | 0.669 | 0.562 |
| KEEP F1, PolQA validation (plqaval) | **0.731** | 0.691 | 0.647 |
| Qwen3-14B correct on 856 Polish questions from the chops (all 16 snippets: 85.0%, 3,856 tokens): all / PoQuAD 356 / PolQA 500 | 86.2% / 76.7% / **93.0%** (240 tokens) | **86.6%** / **79.2%** / 91.8% (239 tokens) | 85.5% / 76.7% / 91.8% (255 tokens) |
| Qwen3-14B correct on 100 Polish 2-hop questions ([D](#d-polish-data)) (all 20 paragraphs: 33%) | **56%** (package chops; trainer's eval decoder: 51%) | 44% | 43% |
| Polish rerank pools (250 queries, 16 passages): nDCG@10 / Hit@1 / chops F1 (package, raw chops) | 0.939 / 0.918 / **0.421** | | **0.953 / 0.934** / 0.418 |
| tokens per 16-passage Polish pool | **4,968** | | 7,007 |
| KEEP F1 on non-Polish holdouts: mixed val / QASPER / rerank 8 languages / MSC | 0.322 / 0.212 / 0.488 / 0.632 | 0.340 / 0.223 / 0.486 / 0.680 | **0.394 / 0.288 / 0.542 / 0.675** |

The multi-hop stage fixed the Polish weak spot (2-hop 44% → 51–56%, vs 48% in English) and raised the one-hop F1 too; the
856-question score is flat (738 vs 741 of 856, within noise). Not better in everything: mmBERT-base-pl ranks Polish passages
slightly better, and pl-ModernBERT is clearly weaker outside Polish (its tokenizer is Polish-only; even "Q" of "Question:" is
an unknown token), so the `-pl` mmBERT folders stay the choice for mixed-language text. The 856-question baselines were
re-run on 16 Nov (85.0% / 85.5%; the earlier run gave 85.2% / 85.6%). Two 2-hop numbers for stage 5: 51% from the trainer's
eval decoder (`mm_train.py --eval-only`), 56% from `chopper_rag` chops (bf16, package decoder; 71/100 identical chop sets),
which is also how the 43% for mmBERT-base-pl was measured.

**Name:** "chopper" is the component that cuts fragments. Checkpoints from before the rename are called `reader.pt`, and the scripts load them under either name.

---

## Training: hardware, time, memory

### Reproduce the released chopper

The released universal chopper (🤗 [`wiiiktor/chopper-0.31B`](https://huggingface.co/wiiiktor/chopper-0.31B), the same
weights as `chopper_mmbert/mmbert-base`) is three runs of `scripts/chopper/mm_train.py` on mmBERT-base, each continuing from
the previous one. [`chains/full_recipe.sh`](../chains/full_recipe.sh) downloads the dataset repo and runs them with the
original flags:

| stage | data (folder of 🤗 [`wiiiktor/chopper_demo`](https://huggingface.co/datasets/wiiiktor/chopper_demo)) | rows | flags beyond the defaults |
|---|---|---|---|
| 1 | dataset A + B (`benchmark_chains/`, `wikipedia_chains/`) | 54,000 | `--accum 4` |
| 2 | rerank set (`rerank_set/`) | 54,923 | `--keep-w 0.15 --accum 4` |
| 3 | final mix (`final_mix/train/`) | 102,654 | `--keep-w 0.15 --accum 4 --lr-shape flat-anneal --anneal 0.25` |
| 4 (Polish variants only) | `polish/train/` | 31,587 | as stage 3 |

All stages use LR 3e-5 (heads 1e-3), 8,192-token inputs and one epoch. Together about 17 hours on one RTX 3090. For
another base, first fit the rows to its tokenizer with `scripts/chopper/fit_splits.py`.

Everything was built and trained on **one NVIDIA RTX 3090 (24 GB)**. No cloud.

| step | model | time | peak VRAM |
|---|---|---|---|
| retrieval contexts | Qwen3-Embedding-0.6B + bge-reranker-v2-m3 | 0.46 s / question (18k ≈ 2.3 h) | ~6 GB |
| fragment labels | Qwen3-14B-AWQ in vLLM | ~2,640 questions / h (18k ≈ 7 h) | ~21 GB |
| follow-up questions | Qwen3-14B-AWQ in vLLM | 9k in < 1 h | ~21 GB |
| universal chopper | mmBERT-base, full fine-tune, 1 epoch, accum 4 | 0.18 s / step → 54k ≈ 2 h 45 min | 3.4 GiB |
| integrated chopper | MiniCPM3-4B 20% slice + LoRA, 1 epoch, passages read twice | 1.8 s / step → 54k ≈ 27 h | 11.7 GiB |

Software: PyTorch 2.12, transformers 5.10, peft, vLLM (MiniCPM3-4B's own model code needs transformers 4.47; `scripts/mla/` runs it in plain PyTorch).

### Training curves

<img alt="Training curves: chopper KEEP loss, train F1 and balanced accuracy, val answer-in-kept and kept share for mmBERT-base, mmBERT-small and the 20% MiniCPM3-4B slice (all 54k mixed); MiniCPM3-4B answerer val luna-judged correct, tok, exp(−CE) and follow-up recall, one panel per benchmark with both training arms, against training rows seen" src="../figures/training_curves.png">

- The x axis is training rows seen. All three choppers were trained once on all 54,000 rows mixed (benchmark +
  Wikipedia).
- The three answerer panels are one per benchmark. Colour is the metric, all higher-is-better: correct as judged by
  gpt-5.6-luna (exact match is not shown, see Answer quality), tok, exp(−CE) (CE turned into the mean per-token
  probability) and, on MuSiQue only, how often it asks a follow-up when one is needed. Line style is the training arm:
  solid = trained on the chopper's fragments, dashed = on the Qwen3-14B labeller's. Both are scored on the chopper's
  validation fragments.
  - **MuSiQue**: multi-hop questions built by chaining 2–4 single-hop Wikipedia questions, composed so that no hop can
    be skipped. Of the 100 validation questions, 62 have every needed paragraph among the 16 passages and are graded on
    the answer. The other 38 miss a hop, so the right move is a `[search]` follow-up. The hardest set: the answer
    string is in the fragments for .74 of the 62, and the answerer still has to combine the facts.
  - **HotpotQA**: two-hop questions written by crowdworkers over two linked Wikipedia paragraphs, either a bridge (find
    an entity, then a fact about it) or a comparison of two entities. 96 of the 100 have both paragraphs among the 16.
    The answer string is in the fragments for .83 of them, and the answerer gets about 95% of those.
  - **TriviaQA**: quiz questions written independently of any text, with evidence matched to them later. Each asks for
    one fact, but with indirect quiz-style clues, and many answers have several valid names (where exact match was most
    wrong). 98 of the 100 are graded. The answer string is in the fragments for .72 of them; the answerer scores slightly
    above that, because MiniCPM3-4B already knows some answers.
- Train lines are 500-row rolling means.
- Validation points are the mean over MuSiQue, HotpotQA and TriviaQA, at p > 0.5 with no span shaping, which is the
  setting every chopper logs during training.
- Regenerate with `scripts/plots/plot_curves.py`; the plotted numbers are also in `figures/curves.json`.

### Chopping speed

One read = the cached question + 16 passages read twice, RTX 3090:

| chopper | weights used per token | time per read |
|---|---|---|
| universal: mmBERT-base, 8k tokens read once | 0.31B | 155 ms |
| integrated: MiniCPM3-4B 10% slice (4 heads + 320 neurons per layer) | 0.39B | 410 ms (~2,600 tokens, plain PyTorch) |
| integrated: MiniCPM3-4B 20% slice, as trained (LoRA as separate matmuls) | 0.76B | 437 ms (~4,600 tokens) |
| same, LoRA merged into the slice weights | 0.76B | 394 ms |
| **same, merged + `torch.compile`** (passages padded to a 512-token bucket) | 0.76B | **277 ms** |
| same, merged + CUDA graphs (`torch.compile` "reduce-overhead") | 0.76B | 1,065 ms (slower: re-captured for every new length) |

All four 20% rows are on the same 40 validation questions, which average ~4,600 passage tokens. Each time includes
the full model's prefill of the question (87 ms), which a host serving a real session already has in its cache. The
merged and compiled paths agree with the trained one on 99.97% of the p > 0.8 keep decisions (largest change of a
keep probability: .065, bf16 rounding). Compiling takes ~13 minutes once per bucket shape; `scripts/mla/mla_speed.py`
reproduces the table.

**The integrated chopper never runs the LM head.** It outputs one KEEP probability per token through a hidden→1
linear layer, not a next-token distribution over the vocabulary, which would cost more than the slice itself.

Two things make the slice cost what it does. MiniCPM3-4B is deep (62 layers). The slice also keeps two compressions
whole in every layer, the query compression (2560 → 768) and the latent (2560 → 288), because the latents it writes
for its own tokens must have the full model's format.

---

## Results

All results are on the 300 validation questions (100 per dataset). Every model is trained for one epoch. Three numbers
written as `a / b / c` are MuSiQue / HotpotQA / TriviaQA.

### How to read the metrics
- **Character precision / recall / F1:** the chopper's kept characters compared with the characters the Qwen3-14B
  teacher quoted (spaces ignored, so the metric does not depend on the tokenizer).
  - Precision = the share of kept text that the teacher also kept.
  - Recall = the share of the teacher's text that the chopper kept.
  - F1 = 2·P·R / (P + R), the harmonic mean, which is pulled toward the lower of the two. A chopper cannot score
    well by keeping everything or by keeping almost nothing.
- **Answer-in-kept:** the share of questions whose gold answer string appears inside the kept text. It is the ceiling
  for an answerer that reads only the fragments. It matters more than F1 when the answer appears in several passages:
  the chopper may keep a different but equally good sentence than the teacher did.
- **All-hops:** the share of questions where **every** passage needed for the answer (each hop) is in the set given
  to the answerer. A MuSiQue question needs 2–4 passages; missing one makes it unanswerable.
  - **first 16** = the first retrieval only.
  - **16 ∪ 16** = the first 16 plus 16 from the second query, duplicates counted once (≤ 32 passages).
  - **8 + 8** = the top 8 of each, 16 in total: the same budget as no second search. It checks that a gain is not
    just from reading more passages.

### 1. Answer quality

**The answerer is limited by the chops, not by itself.** The validation questions used here are the ones whose gold
passages are all among the 16 (MuSiQue 62, HotpotQA 96, TriviaQA 98). Each answer is graded by gpt-5.6-luna against
the reference. Exact match is not reported: it marks correct answers in other wording as wrong. The untrained model
scores .11 / .26 / .41 exact but .53 / .74 / .68 judged.

| notes = the integrated chopper's val fragments | MuSiQue | HotpotQA | TriviaQA | MuSiQue: follow-up asked when needed |
|---|---|---|---|---|
| answer string is in the fragments (the ceiling) | .74 | .83 | .72 | |
| untrained MiniCPM3-4B | .53 | .74 | .68 | 0% |
| answerer trained on the Qwen3-14B labeller's fragments (27k rows) | .55 | .79 | .75 | 71% |
| answerer trained on the chopper's own fragments (27k rows) | .56 | .78 | .76 | 87% |

- **Fine-tuning taught the format and when to search.** Exact match rose from .11 to .42 on MuSiQue and asking a
  follow-up from 0% to 71–87%, but judged correctness rose only 2–7 points.
- **The answers it can see, it mostly gets.** HotpotQA is at about 95% of the ceiling; TriviaQA is above it, because
  the model also knows many of the answers. MuSiQue is at .55 of .74: combining two or more facts is the part left to the answerer.
- **Both training arms tie.** Cleaner Qwen3-14B training notes did not help, because at test time it still reads the
  chopper's notes. Training on the chopper's own notes gives lower CE and more follow-up questions.
- **What will move it is a better chopper.** The fragments drop the answer in 17–28% of these questions, and no
  answerer can recover that. A chopper trained from scratch for chopping should keep more of what matters, and the
  answerer should then do very well.

**With near-perfect notes it does.** The same questions, with the Qwen3-14B labeller's spans as the notes (about 260
characters per question; the answer string is in them for .94 / .84 / .87):

| notes = the Qwen3-14B labeller's val spans | MuSiQue | HotpotQA | TriviaQA | MuSiQue: follow-up asked when needed |
|---|---|---|---|---|
| untrained MiniCPM3-4B | .65 | .72 | .84 | 0% |
| answerer trained on the Qwen3-14B labeller's fragments | **.84** | **.84** | **.88** | 79% |
| answerer trained on the chopper's own fragments | .73 | .81 | .80 | 95% |

- MuSiQue goes from .55 to **.84** with the same answerer; only the notes changed. HotpotQA reaches its ceiling (.84).
- Each answerer is best on the notes it was trained on. Trained on the chopper's fragments, it scores lower on clean
  notes (.73 on MuSiQue), so a better chopper should be paired with an answerer trained on clean notes.
- Both LoRAs are on 🤗 [`chopper_minicpm3/answerer/`](https://huggingface.co/wiiiktor/chopper_minicpm3/tree/main/answerer): `chopper-notes/` for this chopper, `clean-notes/` for a better one.

### 2. The chopper

Decoded at p > 0.8, gaps ≤ 5 tokens merged, runs < 4 tokens dropped:

| chopper | trained on | character F1 | answer-in-kept | fragments / question |
|---|---|---|---|---|
| teacher: Qwen3-14B quotes (saw the answer) | — | 1 (by definition) | .62 / .80 / .83 | — |
| 🟧 **universal: mmBERT-base** (0.31B), on HF | 54k mixed | **.55 / .64 / .39** ¹ | **.48 / .80 / .80** | 2.5 / 3.2 / 5.0 |
| 🟧 **universal: mmBERT-small** (0.14B, size-matched), on HF | 54k mixed | .53 / .61 / .33 ¹ | .47 / .81 / .74 | 2.5 / 3.0 / 5.5 |
| 🟪 **integrated: 20% MiniCPM3-4B slice** (0.76B of weights used per token), on HF | 54k mixed | .52 / .58 / .35 | .47 / .80 / .69 | 2.6 / 3.6 / 4.9 |
| same, threshold raised to p > 0.85 | 54k mixed | .56 / .61 / .38 | .45 / .77 / .67 | 2.3 / 3.4 / 4.1 |
| same, threshold lowered to p > 0.6 | 54k mixed | .41 / .48 / .25 | .51 / .84 / .76 | 3.5 / 4.2 / 8.2 |

¹ token-level F1 from the training script's own eval (character-level scoring agrees to ±.01).

Both mmBERT choppers were trained once on all 54k rows mixed. Training on the benchmark rows first and continuing on
the Wikipedia rows gave tighter fragments but lost the answer more often on the benchmarks, so those versions were
dropped.

On the 300 Wikipedia validation questions (2-hop / 1-hop), the same decode:

| chopper | trained on | token F1 | answer-in-kept | fragments / question |
|---|---|---|---|---|
| **mmBERT-base** | 54k mixed | **.62 / .72** | .92 / .91 | 3.0 / 1.5 |
| mmBERT-small | 54k mixed | .60 / .68 | .90 / .94 | 3.0 / 1.6 |
| 20% MiniCPM3-4B slice | 54k mixed | .55 / .65 | .90 / .96 | 3.6 / 1.7 |


**The integrated chopper, the 20% MiniCPM3-4B slice, ties mmBERT-small.** At the same share of text kept (4–5%), it
keeps the answer as often (.47 / .80 / .69 against .47 / .81 / .74), and its F1 is within .03 except on Wikipedia
2-hop (.55 against .60): its fragments are longer, ~36 tokens against ~23. No threshold beats mmBERT-small on both
numbers at once. It reads the whole conversation through the full model's latent cache (MLA, see
[Further development](#a-host-with-latent-attention-minicpm3-4b)), which these one-question benchmarks do not test:
here the "conversation" is just the question, so a test with long real sessions is still to do.

**Decision head:** mmBERT's own answer/search head never predicts *search*. That decision has to come from the
answering model.

### 3. Second retrieval with a written follow-up question

MuSiQue, all gold hops present among the passages:

| second query | first 16 ∪ new 16 | first 8 + new 8 (same budget) |
|---|---|---|
| none (first 16 only) | .62 | — |
| question + chopper fragments | .77 | .65 |
| question + the gold hop-1 passage | .76 | .69 |
| **follow-up question written from the chopper's fragments** | **.87** | **.81** |
| follow-up question written from the gold hop-1 passage | .93 | .89 |
| question + fragments of the **rerank-pilot chopper** (§5, continued run) | .81 | .74 |

HotpotQA and TriviaQA are already at .96–1.00 after the first search.

The follow-up questions here are written by Qwen3-14B-AWQ (`mm_subq.py`), without seeing the answer. Writing them
is also the answerer's job; its own numbers come with the answerer run ⏳.

**End to end, every validation question counted** (luna-judged; rerank-pilot chopper of §5; MiniCPM3-4B answerer). Earlier
tables count only questions whose gold passages were all among the first 16; here the questions the search is meant to
rescue count too.

| reading → searching | MuSiQue | HotpotQA | TriviaQA |
|---|---|---|---|
| first 16 only | .39 | .78 | .73 |
| one search, query = question + kept fragments, chop the 8 + 8 pool | .47 | .79 | .71 |
| same, the second round must answer | .50 | .79 | .72 |
| one search, follow-up question written by Qwen3-14B | .47 | .80 | .74 |
| native tool calls: the answerer writes one self-contained question per missing hop (up to 3) | .56 | .78 | .71 |
| **same, trained on hop questions rewritten into natural English** | **.61** | .76 | .74 |

The last row uses MiniCPM3-4B's own trained tool-call format (`<|tool_call_start|>` … `search(query="…")` …
`<|tool_call_end|>`; the untrained model never called the tool on our questions). A LoRA was trained on 18,086 chats
(`scripts/tool/`): MuSiQue's published per-hop sub-questions with the earlier hop's answer filled in, every search
answered by the chopper cutting the retrieved passages **with the hop question as its query**, plus chats that need no
search. On validation it searched on 43 MuSiQue questions and on no HotpotQA or TriviaQA question. The first version
copied the training data's knowledge-base wording ("What is the founded by of Gagosian Gallery?"); with every training
hop question rewritten into natural English by Qwen3-14B (`scripts/tool/tool_natq.py`) it asks "Who founded Janatha
Vimukthi Peramuna?" and MuSiQue rises to .61 (47 questions searched, again none of the other 200).

### 4. Integrated chopper: exactness

The rewiring is **exact**. Checked at fp32 on MiniCPM3-4B: cached and uncached passes, the rewired and the original
model, and the full-width slice agree to rounding (max logit difference ≤ 1.2e-4), so the full model is unchanged
and the slice reads the full model's cache correctly.

Chopping quality is in [section 2](#2-the-chopper): it ties mmBERT-small. Matching a 0.14B encoder takes a 0.76B
slice of a model that was never trained to chop, which is why a slice trained with the model is the next step.

---

### 5. Rerank pilot: 8 languages, business documents, "no answer here"

A second training set for the universal chopper, aimed at what rerank customers search: support and help centres,
internal knowledge, finance, legal, e-commerce, technical docs, health and manuals, in English, Chinese, Spanish, German,
French, Japanese, Portuguese and Polish (`scripts/rr/`, design in `scripts/rr/taxonomy.json`).

- **Rows:** a seed passage (FineWeb / FineWeb-2, or Qwen3-14B-written where the web is thin) + 15 near neighbours of
  the same kind; one query per row (keywords, question, long, compound, no-answer), 70% naming the seed's organisation
  or product; common-knowledge and vague queries filtered out.
- **Labels:** yes/no per passage by gpt-5.6-luna with the passage's source shown, re-checked by GPT-6 Luna (which beat
  luna 5.6 in blind adjudication by Claude Opus 5.5 and GPT-6.1 Sol); Qwen3-4B then picks the 1–3 whole sentences that
  carry the answer. A selected passage keeps its metadata tag; tags are shown on half of the rows.
- **No-answer rows:** 30% of training, made by deleting the answer sentences from otherwise intact pools (filler
  passages from other rows taught a shortcut). Judging cost for the 40k-row pilot: about $44.
- **Training:** mmBERT-base continued from the 54k chopper, 54,923 rows (new rows + 20% of the old ones + no-answer
  rows), kept-token loss share 0.15, read at p > .5. Continuing beats a fresh start on everything measured.

| | 54k chopper | pilot chopper |
|---|---|---|
| F1 on the 8-language holdout (2,000 rows) | .30 | **.465** |
| says "search" on pools with the answer deleted / real no-answer queries | 0 / 0 | **.69 / .58** |
| wrongly says "search" on rows that have an answer | 0 | .115 |
| text kept on the benchmarks | 3.7 / 5.2 / 3.5% | **3.0 / 4.7 / 2.7%** |
| luna-judged answers, MiniCPM3-4B answerer, first pool | .63 / .78 / .78 | .60 / .81 / .75 |

Answers are tied (differences under about .08 are noise at 62–98 questions); the gains are less text and the ability
to say "nothing here". MuSiQue keeps its hop-1 gold passage 98% of the time but hop 2 only 58%; weighting hop-2 tokens
in training did not move it, the search step of §3 does. The full rerank set (54,923 rows) is `rerank_set/` in the dataset repo; the
released chopper went through it as stage 2 ([recipe](#reproduce-the-released-chopper)).

#### The chopper as a reranker

The chopper's KEEP head already says which passages matter, so the same pass can rank them. Relevance of a passage =
mean p(KEEP) of its 16 most likely tokens (`Chopper.run(...).ranking()` / `Chopper.rerank()` in chopper-rag ≥ 0.1.4).
Test: every 5th row of the holdout above (`final_mix/val/*_rrval_notag` in the dataset repo; 400 queries, 50 per language, 388 with at least one answer passage, 16
passages each, no metadata tags), the released universal chopper (mmBERT-base) in one pass against three cross-encoders
that score each (query, passage) pair separately. Gold = the passages holding the judged answer sentences.
Script: `scripts/rr/chopper_as_reranker.py`.

| ranking by | nDCG@10 | MRR | Hit@1 | Hit@3 | Recall@3 | GPU s / query |
|---|---|---|---|---|---|---|
| chopper: mean of the 16 highest token p(KEEP) | **0.973** | 0.982 | 0.972 | 0.987 | 0.952 | **0.20** |
| chopper: highest token p(KEEP) | 0.970 | 0.977 | 0.967 | 0.979 | 0.944 | (same pass) |
| chopper: number of kept tokens | 0.952 | 0.960 | 0.951 | 0.961 | 0.924 | (same pass) |
| bge-reranker-v2-m3 | 0.984 | 0.990 | 0.985 | 0.992 | 0.959 | 0.20 |
| Qwen3-Reranker-0.6B ⚠️ | 0.977 | 0.982 | 0.972 | 0.992 | 0.959 | 0.77 |
| Qwen3-Reranker-4B | 0.986 | 0.993 | 0.990 | 0.997 | 0.963 | 3.3 |

nDCG@10 by language (chopper / bge-reranker-v2-m3 / Qwen3-Reranker-4B): de .970/.983/.996, en .975/.993/1.00,
es .991/.996/.997, fr .975/.965/.967, ja .968/.983/.984, pl .955/.979/.974, pt .991/.986/.983, zh .962/.989/.985.

- The chopper was never trained to rank; a small per-passage head trained on reranker scores should close the gap.
- ⚠️ Gold passages were only judged where Qwen3-Reranker-0.6B scored > 0.3 (plus the seed, a 5% audit and fully read
  generic rows), so that model is favoured by construction.
- Easy test: usually one answer passage among 16 same-kind neighbours, and every model scores above 0.97. It shows the
  chopper is in the same league; larger or harder pools are needed to separate the models.
- Times are GPU forward passes on an RTX 3090 shared with a training run; these rows are long (up to ~8k tokens per
  query), hence 0.20 s rather than the 50 ms of the 2,400-token benchmark inputs.


#### MTEB submission: ranking long candidate lists in rounds

Relevance is relative to the passages read in the same pass, so scores from separate passes do not compare: with 100
candidates per query (two passes), HotpotQAHardNegatives fell from 0.856 (top 50, one pass) to 0.835 (top 100). Since
chopper-rag 0.1.11 / mteb#5974, lists of more than 50 are ranked in rounds: blocks of 50 in the retriever's order, the
best 25 of each read together, then the best 10 of those read together once more. Lists of up to 50 get one plain read.

| HotpotQAHardNegatives, top 100 of uibk-embedding-v1 (1,000 queries) | NDCG@10 |
|---|---|
| uibk-embedding-v1 alone | 0.810 |
| chopper, one ranking (two passes) | 0.835 |
| chopper, top 50 only, one pass | 0.856 |
| chopper, 2 × 50 → best 25 each → final 50 | 0.863 |
| **chopper, 2 × 50 → best 25 each → final 50 → best 10 re-read** | **0.876** (halves of the queries: 0.877 / 0.874) |
| same, first stage multilingual-e5-large-instruct (HotpotQA-PLHardNegatives, Polish) | 0.757 (one ranking 0.728) |

Re-reading the top 10 of short lists too lowered StackOverflowDupQuestions 0.688 → 0.636, so short lists are left as
they were. Other splits tried (1-20 + 21-100, 1-32 + 33-96, four blocks of 50) scored 0.857-0.875. Scripts:
`scripts/rr/uibk_first_stage.py` (first stage), `scripts/rr/hn_combo*.py` (rounds; paths are local). Results: embeddings-benchmark/results#850.
**Clean reproduction:** [`examples/hotpotqa_hn/run.py`](../examples/hotpotqa_hn/) ships the first stage's top 100 and gives
0.810 → 0.8756 with `chopper-rag` 0.1.11; with BM25 as the first stage, 0.585 → 0.793.

#### Chopper vs XProvence, Provence and LLMLingua-2

Two tests, run 16 Nov 2026 (scripts `scripts/rr/compare_pruners.py`, `scripts/rr/compare_pruners_theirs.py`).

**1. Our 8-language rerank holdout** (rrval_notag, 400 queries × 16 passages; gold = answer sentences accepted by the LLM judge;
character level). Caveat: the gold labels come from our own labelling pipeline, which favours Chopper.

| method | recall | precision | F1 | text kept | nDCG@10 | s / query |
|---|---|---|---|---|---|---|
| Chopper (raw chops) | 0.640 | 0.357 | **0.458** | 3.4% | 0.974 | **0.26** |
| Chopper, whole sentences | 0.680 | 0.316 | 0.432 | 4.1% | 0.974 | 0.26 |
| XProvence v2, threshold 0.1 / 0.3 / 0.7 | 0.414 / 0.263 / 0.092 | 0.037 / 0.068 / 0.224 | 0.068 / 0.108 / 0.130 | 21.5% / 7.4% / 0.8% | **0.985** | 0.43–0.45 |
| Provence (English rows only), 0.1 | 0.499 | 0.069 | 0.121 | 9.9% | 1.000 (n = 50) | 0.50 |
| LLMLingua-2, rate 0.33 / Chopper's rate | 0.296 / 0.027 | 0.019 / 0.022 | 0.036 / 0.024 | 29% / 2.3% | – | 0.58 |

**2. XProvence's own benchmark** (arXiv 2601.18886, Bergen runs released by the authors): their questions, top-5 retrieved
documents (BGE-M3 + bge-reranker-v2-m3 over Wikipedia for MKQA / TyDi QA; given documents for XPQA / MedExpQA), their prompts,
their metric (Recall_char3gram; MedExpQA: accuracy of the chosen option). Each method's output replaces the documents in their
exact prompt; rebuilding the prompts with untouched documents reproduces theirs on 3,600 of 3,600 rows, and our metric gives their
stored per-row scores on 3,600 of 3,600. 24 sets × 150 questions; family scores are means over languages; "+t" = Chopper plus the
Wikipedia title (XProvence keeps titles). Score (share of the text removed):

| | MKQA (10) | TyDi QA (3) | XPQA (7) | MedExpQA (4) |
|---|---|---|---|---|
| **Qwen3-14B** | | | | |
| all documents | 0.462 | 0.754 | 0.376 | 0.940 |
| no documents | 0.346 | 0.391 | 0.220 | 0.692 |
| Chopper raw / whole sentences | 0.395 (93%) / 0.400 (90%) | 0.673 (93%) / 0.693 (92%) | 0.264 (95%) / 0.286 (87%) | 0.695 / 0.698 (97–98%) |
| Chopper + title, whole sentences | 0.409 (90%) | 0.695 (91%) | 0.286 (87%) | 0.698 (97%) |
| XProvence 0.1 / 0.3 / 0.7 | 0.455 / 0.443 / 0.402 (36 / 58 / 85%) | 0.737 / 0.728 / 0.683 (57 / 71 / 84%) | 0.369 / 0.295 / 0.211 (23 / 78 / 99.6%) | 0.930 / 0.845 / 0.695 (8 / 52 / 99%) |
| Provence 0.1 (English sets only) | 0.666 (74%) | 0.707 (71%) | – | 0.887 (45%) |
| LLMLingua-2, rate 0.33 | 0.408 (65%) | 0.576 (67%) | 0.307 (64%) | 0.847 (64%) |
| **aya-expanse-8b** (the paper's answer model; bf16 here, int4 in the paper) | | | | |
| all documents (paper's own run: 0.490 / 0.774 / 0.460) | 0.493 | 0.777 | 0.474 | 0.847 |
| no documents | 0.425 | 0.423 | 0.417 | 0.447 |
| Chopper whole sentences / + title | 0.414 / 0.424 (90%) | 0.712 / 0.717 (91%) | 0.410 (87%) | 0.453 (97%) |
| XProvence 0.1 / 0.3 / 0.7 | 0.484 / 0.461 / 0.415 | 0.781 / 0.762 / 0.712 | 0.463 / 0.407 / 0.381 | 0.852 / 0.720 / 0.450 |
| LLMLingua-2, rate 0.33 | 0.435 | 0.608 | 0.423 | 0.680 |

Pruning time per question (5 documents, RTX 3090): Chopper 0.03 s, Provence 0.06 s, LLMLingua-2 0.12 s, XProvence 0.17 s.

Reading: at matched aggressive compression (Chopper ~90% vs XProvence 0.7 at 84–99%) Chopper ties or wins on every set with both
answer models; XProvence's lighter settings keep more text and lose less accuracy. With aya-expanse-8b, whose closed-book scores
are high, any strong pruning lands close to closed-book on MKQA and XPQA. MedExpQA (one long explanation per question) is a clear
Chopper failure: it removes what the answer needs. Next: a Chopper trained on bge-reranker-v2-m3 (XProvence's base, Apache 2.0),
mainly to close the ranking gap (0.974 vs 0.985).

### 6. Long-conversation memory: LoCoMo and LongMemEval

Does the chopper still work when the "documents" are a user's own past conversations? This is the long-session use
case: what someone said weeks ago, what changed since, and what was never said. Two public benchmarks:
- **LoCoMo** ([Maharana et al., 2024](https://arxiv.org/abs/2402.17753)): 10 long two-person conversations with
  dated sessions. Question categories: single-hop, multi-hop, temporal, open-domain, and adversarial (never said).
- **LongMemEval-s** ([Wu et al., 2025](https://arxiv.org/abs/2410.10813)): 500 questions, each over its own history
  of about 50 user–assistant sessions (~115k tokens). Question types: single-session, multi-session, temporal
  reasoning, knowledge updates (the latest fact wins) and abstention.

**Setup** (`scripts/memb/`):
- **Passages:** every session is cut into passages of consecutive turns (~110 words, never across sessions), each
  tagged with its session date (`<src>2023/05/28 (Sun) 21:04 | chat …</src>`).
- **Searching and chopping:** a question searches only its own history, with the same retriever as above. The chopper
  cuts the first 16 passages, then the MiniCPM3-4B answerer runs the native tool-call loop of §3 (up to 3 searches),
  and luna judges.
- **Sample:** 300 questions per benchmark, stratified by category. The totals are reweighted to each benchmark's real
  category mix; LoCoMo leaves out the adversarial category in the total, as the papers below do.
- **The reference arms follow [Memory Tax](https://arxiv.org/abs/2610.34073)** (see below):
  - **naive RAG:** the 10 best raw passages, no chopper;
  - **gold:** only the passages that hold the evidence;
  - every answer compared with RAG, question by question: the chopper's wins (benefit) and losses (tax).

| luna-judged, MiniCPM3-4B answerer | LoCoMo (cat. 1–4) | LoCoMo adversarial | LongMemEval-s |
|---|---|---|---|
| naive RAG, top 10 raw passages | **.51** | .00 | **.49** |
| mmBERT chopper, first 16 only | .39 | .00 | .42 |
| mmBERT chopper + tool-call loop | .40 | .00 | .43 |
| MiniCPM3 slice chopper (grouped-piece retrain, step 9,000), first 16 only | .30 | .00 | .39 |
| MiniCPM3 slice chopper + tool-call loop | .31 | .00 | .39 |
| gold evidence passages only (ceiling) | .57 | — | .59 |

| diagnostics | LoCoMo | LongMemEval-s |
|---|---|---|
| any evidence passage in the first 16 (search) | .95 | .97 |
| evidence kept in the chopper's notes, mmBERT / slice (RAG's 10 raw passages: .93 / .94) | .71 / .80 | .83 / .76 |
| notes length, mmBERT / slice (history: ~20k / ~115k tokens) | 74 / 68 words | 89 / 66 words |
| searches per question, mmBERT / slice | .14 / .03 | .05 / .02 |
| questions the chopper + loop wins / loses against naive RAG, mmBERT / slice | 8 / 31 · 12 / 40 (of 240) | 18 / 35 · 20 / 55 (of 300) |

**What it shows (9 Nov 2026):**
- **The 4B answering model is the ceiling, not the search or the chopper.** With only the gold evidence it scores .57 / .59,
  against 73.4 for the Qwen3.5-4B answering model in Memory Tax. It never says "not mentioned" (0 on every abstention and
  adversarial question), rarely states preferences, and copies relative dates ("last week") instead of resolving them against
  the session date. It was trained on short single-fact answers; conversation memory needs its own answering-model rows ⏳.
- **The chopper costs .04–.12 against naive RAG** here (the "memory tax"). Most of the loss is on multi-session aggregation and
  preference questions, where it keeps less of the evidence; on single-session recall and knowledge updates the mmBERT chopper ties
  or beats RAG with much shorter notes.
- **The search loop rarely fires** on these questions (2–14%), so it adds about .01.

**Published numbers to compare with** (their setups, judges and answerers, not ours):

| source | system | LoCoMo | LongMemEval-s |
|---|---|---|---|
| Memory Tax, Table 1 (Qwen3.5-4B answerer) | naive RAG, one round / two rounds | — | 70.2 / 72.2 |
| | gold evidence only | — | 73.4 |
| | best memory system (Mem-T / A-Mem) | — | 71.0 / 70.4 |
| Memory Tax, Table 16 (Qwen3.6-27B answerer) | RAG, hybrid search | 75.3 | 77.6 |
| | two-keyword search (IDF) | 58.8 | 46.2 |
| MemT-1.0 | memory inside the model, no history in context | in its 11-benchmark average | — |

The Memory Tax RAG is close to ours: BM25 + Qwen3-Embedding-0.6B, a 0.6B reranker, turn-based chunks with session-date
headers, top 10. Their 4B row is therefore the nearest comparison for a 4B answerer. Their judge is Qwen3.6-27B
(95% agreement with human labels); ours is gpt-5.6-luna.

**Planned next** ⏳:
- **Robustness:** padding each history with unrelated sessions (the answers should not change) and planting hostile
  instructions in passages (the chopper should drop them, the answerer should never repeat them).
- **Harder memory benchmark:** MINT-Eval, value tracking under many conflicting versions; naive RAG scores only 28.6
  there in Memory Tax.

#### Related work we build on
- **Memory Tax: Dissecting the Net Value of Agent Memory** (He, Zhoubian, Yang, Wen, Wang, Hu, Yang, Zhang, Nie, Han,
  Zhai, 2026; [arXiv 2610.34073](https://arxiv.org/abs/2610.34073)).
  - **Finding:** across 11 memory systems, 3 benchmarks and 3 answerers, naive RAG over the raw history beats most
    memory systems.
  - **Diagnosis:** memory helps on some questions and loses others. The losses ("tax") come from evidence lost while
    building memory, evidence made harder to find, and fragility when the answerer changes.
  - **Fixes:** keep a path back to the raw history (Mem-T on LongMemEval-s 75.0 → 80.0), and write past queries and
    their evidence back into memory.
  - **What we take from it:** our evaluation protocol (RAG and gold references, per-question benefit and tax) and the
    headroom argument: popular benchmarks are retrieval-friendly, MINT-Eval, RealMem and KnowMe-Bench are not.

  The chopper is a question-time memory over raw text that stays searchable, the design their "recoverable
  deviations" and "just-in-time" sections point to.
- **MemT-1.0: Towards Memory-Native Evolution** (MemTensor, 2026; [arXiv 2610.26825](https://arxiv.org/abs/2610.26825)).
  - **What it is:** memory written into the model's own state, token by token (gated delta-rule updates, a
    mixture-of-storage), trained on 34B tokens.
  - **Results:** MemT-1.0-Flash averages 50.6 on 11 memory benchmarks, against 38.1 for the best in-weights baseline.
    Nano cuts per-conversation storage 66× against a full cache at 128K.
  - **Its own caveat:** text memory still scores higher overall, notably on LoCoMo and MemoryAgentBench.
  - **What we take from it:** this matches what we saw before switching to text: a fact injected into a recurrent
    model's state was recalled about 18× worse than the same fact read as text. It is why this project compresses
    text instead of state, and its benchmark list is where we take our memory tests from.

### 7. Multi-hop: where answers get lost

**How much of a reasoning chain survives the chopper?** Judged per hop count, not per benchmark: 100 MuSiQue dev questions each
at 1, 2, 3 and 4 hops (1-hop = the natural first sub-question of a 2-hop question). Each question keeps MuSiQue's own 20
paragraphs (every hop's paragraph is among them, so there is no retrieval step and first-stage recall is 100% by construction) and gets **one cut**: the chopper cuts once and Qwen3-14B (4-bit, no fine-tuning) answers once from the chops
(exact quotes cut out of the snippets),
judged by gpt-5.6-luna. A question survives hop *k* if the chops keep text from the paragraph stating hop *k*'s fact; then the
answer itself must be in the chops. Scripts: `scripts/hopstudy/`. Interactive version:
[Chopper 0.3B close to Opus 5.5](https://claude.ai/artifact/SKT1Zx9ZZ85FExPZ53dV6K).

| questions of 100 keeping every hop and the answer | 1-hop | 2-hop | 3-hop | 4-hop | size |
|---|---|---|---|---|---|
| first universal chopper (datasets A + B, rerank-continued) | 72 | 31 | 12 | 2 | 0.31B |
| **final chopper** (final mix) | **96** | **69** | **64** | **47** | 0.31B |
| Qwen3-14B as note-taker | 89 | 72 | 39 | 23 | 14B |
| Claude Opus 5.5 as note-taker, without the answer | 99 | 88 | 67 | 56 | ~10,000B (estimate) |

Qwen3-14B correct answers; in brackets, only questions whose chops kept every hop and the answer:

| Qwen3-14B answering from | tokens | 1-hop | 2-hop | 3-hop | 4-hop |
|---|---|---|---|---|---|
| all 20 snippets | 2,620 | 84 | 28 | 22 | 12 |
| **chops from the final chopper** | **228** | **83** (82) | **48** (44) | **45** (35) | **29** (21) |
| chops from Opus 5.5 | 144 | 90 (90) | 64 (60) | 55 (40) | 43 (30) |
| gold chops (each hop's gold sentences) | 217 | 86 | 63 | 52 | 37 |

- **Fresh multi-hop data with exact labels is what moves the chopper.** Re-running its last 8 layers with its own first-pass
  marks ("recycling") added nothing in correct answers, for 36% more compute, and is not used.
- **Opus's lead is chaining, not memory:** without the gold answer it scores the same, and leaving out the 156 questions it
  answers from memory alone changes nothing.
- **The answering model needs no fine-tuning:** Qwen3-14B with the chopper's chops more than doubles its 3–4-hop score with
  11× fewer tokens.
- **On 2WikiMultiHopQA dev** (100 questions per type, not used for choosing the model) the final chopper keeps the answer for
  73–83% of questions.

## The operator

`operator-for-llm-with-mmbert.py` implements it with the universal chopper (shared code in `scripts/operator_common.py`).
An operator for the integrated chopper, where the chopper is a slice of the answering model itself, is ⏳.

| | universal chopper (this operator) | integrated chopper ⏳ |
|---|---|---|
| chopper | mmBERT-base or -small, a separate 0.31B / 0.14B encoder | a slice of the answering model + its LoRA and KEEP head |
| answering model | **any** Hugging Face decoder-only causal LM (`--model`), with a short instruction or your own answerer LoRA (`--answerer-lora <dir>`) | MiniCPM3-4B |
| what the chopper reads | the question + 16 passages (8k-token window) | the **whole session** from the model's own cache + the 16 passages, twice |

**Assumptions about "any transformer"**: a Hugging Face decoder-only causal LM whose cache is a `DynamicCache` with
`crop()`, i.e. full attention (Llama, Mistral and similar). Sliding-window-only or recurrent caches cannot be rolled
back this way. Without an answerer LoRA the model answers from an instruction, and its `[search]` decisions are
untested.

**Measured so far:** the operator ran end to end on a CPU over a small corpus (229 chunks from the validation
passages): sessions of 3 questions held 151–334 tokens in the cache where plain RAG would have added 2,200–6,350
passage tokens.

```
state: answering model M with its KV cache of the conversation, at position P (the end of the conversation)

loop (max N searches):
  1. passages ← retrieve(query)                               # query = the question, later the follow-up question
  2. DOUBLE PREFILL: the chopper reads  [passages] [the same passages again]
       the second copy can attend to the whole first copy, which gives a causal model a two-way view;
       KEEP is read from the second copy
  3. fragments ← tokens with p(KEEP) > 0.8, gaps ≤ 5 merged, runs < 4 dropped
  4. ROLL BACK: crop M's cache to P (DynamicCache.crop); the chopper's own tensors are simply dropped
     (with the integrated chopper, M never prefilled the passages at all)
  5. M prefills  "Notes: - fragment … Question: …"  and generates
       → an answer                     : done
       → [search] <follow-up question> : query ← follow-up question; keep the notes; go to 1
```

With the **integrated chopper**, step 2 runs on a slice of M's weights (20% today) and reads M's cached conversation
directly. The only extra cost of a retrieval step is that slice reading the passages twice.

**Why the rollback is the point.**
- With plain RAG, the session keeps everything it was ever shown: after 20 lookups that is ~60,000 tokens of passages,
  mostly irrelevant.
- With the operator, the cache is cropped back to P before the fragments go in. After 20 lookups the session holds
  ~2,000 tokens of fragments.
- Rollback is a crop of the cache, so it costs nothing, and the conversation before P is never recomputed.

---

## Rewiring

Rewiring turns a decoder into its own **integrated chopper** (`scripts/mla/`, for latent attention: MiniCPM3-4B):

1. **Score.** Each attention head is scored by the norm of its output, and each MLP neuron by its mean |activation|,
   on calibration text that looks like the task (question + passages). This is Minitron-style activation importance.
2. **Permute.** Every layer is reordered so the most important heads and neurons come first. This changes nothing:
   the full model's output is identical up to floating-point summation order (checked by the script).
3. **Slice.** The chopper is the **leading `frac` share** of every layer: the same tensors, with no copy.
   - The hidden size is not cut, so the chopper's attention can read the full model's cache.
   - It adds a chopper-mode LoRA, applied only when the chopper runs, plus a linear KEEP head.
   - The base weights stay frozen, so the full model is never changed.
4. **Train.** The KEEP head + LoRA are trained on the fragment labels (balanced binary cross-entropy, one epoch).

`--frac` is a parameter: 0.2 gives 8 of 40 heads + 960 of 6,400 neurons per layer in MiniCPM3-4B (19.5% of layer
parameters, plus the two compressions kept whole).

**Why latent attention.** In a model with grouped-query attention, each head reads only its own group's keys and
values, so a slice of a few heads sees only a fraction of the cached conversation (e.g. 1 of 8 groups). With MLA
every head rebuilds its keys and values from the same per-token latent, so a slice of 8 heads reads the whole cache.
`scripts/rewire/` holds the grouped-query version for reference.

**Prior work:**
- Minitron, Flextron and Sheared-LLaMA prune or nest a trained model into a smaller **standalone language model** and
  recover its quality with distillation or continued pretraining.
- LayerSkip uses early exit.
- The approach here borrows Minitron's importance scoring but builds a **nested tagger that shares the host's weights
  and KV cache**, with no general quality recovery.

---

## Further development

### Train a model with its chopper from the very beginning
Rewiring adds the chopper after the fact. A model **pretrained with a nested KEEP slice** (MatFormer-style nesting,
plus a KEEP objective on retrieval-shaped data mixed into pretraining) would have it as a native ability:
- the slice's representations would be shaped for the job;
- the KEEP head would see the full context distribution;
- no per-model rewiring step would be needed.

This is the third version of the chopper in [How it works](#how-it-works): almost free at inference and expected to
be much better than a rewired slice, at half its width. It needs a pretraining run; **contact the repository owner
([wiiiktor](https://github.com/wiiiktor)) to cooperate on it.**

### A host with latent attention: MiniCPM3-4B

MiniCPM3-4B uses **MLA** (multi-head latent attention): every head rebuilds its keys and values from one shared
compressed vector per token, so the cache holds that latent, not per-head keys/values. A slice of a few heads
therefore reads the **whole** conversation cache. Rewiring was checked in fp32: cached and uncached passes, rewired
and original model, and the full-width slice agree to rounding (max logit difference ≤ 1.2e-4).

A 10% slice (4 of 40 heads + 320 of 6,400 MLP neurons per layer) was stopped early in favour of a **20% slice** (8
heads + 960 neurons, LoRA r32), trained for one epoch over all 54k rows mixed. It is **the integrated chopper**: it
**ties mmBERT-small** ([section 2](#2-the-chopper)); its speed is in
[Chopping speed](#chopping-speed). A second epoch (lr 5e-5, new order) finished on 3 Nov and ties
the first: answer kept .46 / .77 / .71 vs .47 / .80 / .69, F1 .54 / .60 / .34 vs .52 / .58 / .35, so the first-epoch
weights stay on Hugging Face.

**10% should be enough if the slice is trained together with the full model** (see above): a slice shaped for the
job during pretraining does not need extra width to make up for a frozen 80%. 20% is the fallback for a slice added
after the fact.

### Toward production long-context sessions
- **Compacting the conversation itself.** The same chopper tags what to keep from the session's own history. The model
  re-prefills only the kept spans, plus verbatim copies or short summaries, which keeps the context from filling with
  noise over a very long session.
- **Session memory.** Store chopped fragments with their source text. Later retrieval can then return already-distilled
  notes instead of raw passages.
- **Cache-aware serving.**
  - The integrated chopper reads the host's KV cache, so it fits naturally next to prefix caching and paged KV.
  - Rollback is a cache crop.
  - The chopper's tensors are transient.
- **Multi-hop at depth.**
  - Chained follow-up questions with an explicit stop rule.
  - Notes are carried across searches and re-chopped as they accumulate.
- **Sizes and families.**
  - Integrated choppers for larger latent-attention models.
  - MoE hosts, where an expert subset could serve as the slice.
- **Benchmark-free training data** (dataset B) at 100k+ questions, and the data-size curve that tells how much is enough.

---

## Credits and licenses

| component | author | license | used for |
|---|---|---|---|
| mmBERT-base / -small | JHU CLSP | MIT | universal chopper |
| Qwen3-4B, Qwen3-14B-AWQ | Qwen team, Alibaba | Apache 2.0 | fragment labels, follow-up questions, dataset B questions and filter; answer model in evaluations and in the demos (Qwen3-14B via OpenRouter) |
| MiniCPM3-4B | OpenBMB / ModelBest | code Apache 2.0; weights [MiniCPM Model License](https://github.com/OpenBMB/MiniCPM/blob/main/MiniCPM%20Model%20License.md) | integrated chopper (20% slice) |
| Qwen3-Embedding-0.6B | Qwen team, Alibaba | Apache 2.0 | first-stage retrieval |
| bge-reranker-v2-m3 | BAAI | Apache 2.0 | reranking |
| Qwen3-Reranker-0.6B | Qwen team, Alibaba | Apache 2.0 | scoring pairs in the rerank dataset |
| Claude Opus 5.5 | Anthropic | API terms | MuSiQue multi-hop span labels (final mix); note-taker in the hop study |
| gpt-5.6-luna, GPT-6 Luna | OpenAI | API terms | YES/NO filtering of rerank rows; answer judging in every evaluation; Polish translations of MuSiQue ([D](#d-polish-data)) |
| LLMLingua-2 | Pan et al., 2024 (Microsoft) | MIT | compared against (README) |
| Provence, XProvence | Chirkova et al., 2025; Mohamed et al., 2026 (Naver) | CC BY-NC-ND 4.0 | compared against (evaluation only) |
| aya-expanse-8b | Cohere Labs | CC BY-NC 4.0 | answer model in XProvence's own benchmark (evaluation only) |
| pl-ModernBERT-base | OPI PIB (AI Lab) | Apache 2.0 | Polish-base chopper |
| polish-roberta-base-8k | Sławomir Dadas (OPI PIB) | Apache 2.0 | Polish-base chopper (queued) |
| PoQuAD | Tuora et al., 2022 (IPI PAN) | CC BY 4.0 (Hugging Face card) | Polish chopper |
| PolQA | [Rybak et al., 2024](https://aclanthology.org/2024.lrec-main.1125) (IPI PAN, LREC-COLING 2024) | CC BY-SA 4.0 | Polish chopper |
| MuSiQue | Trivedi et al., 2022 | CC BY 4.0 | dataset A; hop study; Polish translations ([D](#d-polish-data)); the demos |
| MAUPQA | Rybak et al. (IPI PAN) | CC BY-SA 4.0 | downloaded, not used yet |
| HotpotQA | Yang et al., 2018 | CC BY-SA 4.0 | dataset A |
| TriviaQA | Joshi et al., 2017 | Apache 2.0 *(verify per release)* | dataset A |
| 2WikiMultiHopQA | Ho et al., 2020 | Apache 2.0 | final mix |
| QASPER | Dasigi et al., 2021 (AI2) | CC BY 4.0 | final mix |
| Multi-Session Chat | Xu et al., 2022 (Meta, ParlAI) | MIT | final mix |
| WildChat | Zhao et al., 2024 (AI2) | ODC-BY | final mix |
| FineWeb, FineWeb-2 | Hugging Face | ODC-BY | rerank pools (final mix) |
| Wikipedia | Wikipedia contributors | CC BY-SA 4.0 | dataset B |
| LoCoMo | Maharana et al., 2024 (Snap Research) | CC BY-NC 4.0 | memory benchmark, §6 (evaluation only) |
| LongMemEval | Wu et al., 2025 | MIT | memory benchmark, §6 (evaluation only) |
| PyTorch, transformers, peft, vLLM | Meta / PyTorch Foundation, Hugging Face, vLLM project | BSD-3, Apache 2.0 | training and inference |

**Licenses of what is released here** (commercial use allowed for the mmBERT choppers and the code; by contrast Naver's Provence and XProvence context pruners are CC BY-NC-ND 4.0, non-commercial):
- **Code:** MIT ([LICENSE](../LICENSE)), as the `chopper-rag` package.
- **Datasets:** they inherit from their sources. Because HotpotQA and Wikipedia are CC BY-SA, the derived datasets
  must be **CC BY-SA 4.0** (share-alike). The Polish rows keep their sources' terms: PoQuAD CC BY 4.0, PolQA CC BY-SA 4.0; the Polish MuSiQue translations
  (2-hop evaluation set, multi-hop training set) are CC BY 4.0 like MuSiQue, with attribution to MuSiQue.
- **Models:** follow their base models: MIT for the mmBERT choppers, the Polish ones included; Apache 2.0 for choppers on
  the Polish bases (pl-ModernBERT-base, polish-roberta-base-8k) when they are released. The
  MiniCPM3 chopper derives from the MiniCPM3-4B weights and follows the [MiniCPM Model License](https://github.com/OpenBMB/MiniCPM/blob/main/MiniCPM%20Model%20License.md): free for
  academic research; commercial use is free after registering with OpenBMB / ModelBest (questionnaire linked from the
  [MiniCPM3-4B model card](https://huggingface.co/openbmb/MiniCPM3-4B)).

- **Labels from commercial APIs.** Claude Opus 5.5 (Anthropic) wrote the MuSiQue span labels (`mhtrain2`, `mhret`). They were used for an allowed purpose: training a non-competing model, a small information-extraction and summarization tool (the chopper), not a general-purpose chat or text-generation model. gpt-5.6-luna and GPT-6 Luna (OpenAI) were used only as YES/NO relevance filters for the rerank rows and as answer judges in evaluations; the resulting model is likewise an extraction tool that does not compete with OpenAI's products.

**Citations:** ⏳ (BibTeX for mmBERT, MiniCPM3, Qwen3, BGE-M3 / bge-reranker, MuSiQue, HotpotQA, TriviaQA, Minitron, MatFormer, LoCoMo, LongMemEval, Memory Tax, MemT-1.0).

---

## For AI assistants

This section is a compact, literal summary for chatbots and coding agents that read this README.

```yaml
project: chopper                     # cuts retrieved passages down to answer-bearing fragments
selling_point: "clean RAG inputs from spam tokens: roll the context back and keep only fragments, so a long session survives many lookups"
pipeline: [retrieve, chop, rollback, answer_or_search]
retrieve: {embedder: Qwen/Qwen3-Embedding-0.6B, top: 100, reranker: BAAI/bge-reranker-v2-m3, keep: 16}
chop:
  universal:   # mmBERT, a separate encoder; works with any answering model
    {bases: [jhu-clsp/mmBERT-base, jhu-clsp/mmBERT-small], input: "Question: <q> [SEP] p1 [SEP] … p16", max_tokens: 8192,
     output: per-token p(KEEP), decode: {threshold: "chopper_config.json (base 0.5, small 0.8)", merge_gap_tokens: 5, min_run_tokens: 4}, operator: operator-for-llm-with-mmbert.py}
  integrated:  # a slice of the answering model itself
    {base: openbmb/MiniCPM3-4B, frac: 0.2, kept_per_layer: {heads: 8, mlp_neurons: 960}, lora_rank: 32, trainable: 44.9M,
     reads: "host LATENT cache (whole conversation) + passages twice", keep_from: second_copy,
     read_ms_rtx3090: {as_trained: 437, compiled: 277}, status: "trained 1 epoch on 54k mixed; ties mmBERT-small", operator: "not yet"}
  both: "fine-tuned only; a chopper trained from scratch for the job should be better, the integrated one most (it reads the full conversation cache)"
fragment_format: [passage_index, char_start, char_end, text]   # character offsets into the ORIGINAL passage text
answering_model:
  any: "any Hugging Face causal LM with a croppable DynamicCache; a short instruction, or your own answerer LoRA"
  prompt: "Notes:\n- <fragment>\n…\n\nQuestion: <q>\nAnswer:"
  output: "<answer>  |  [search] <follow-up question>"
  answerer_lora: {base: openbmb/MiniCPM3-4B, status: on HF, chopper_minicpm3/answerer/{chopper-notes,clean-notes}}
training_data:
  benchmark_chains: {rows: 27000, sources: [MuSiQue, HotpotQA, TriviaQA], splits: train, eval_rows: 300}
  wikipedia_chains: {status: done, rows: 27000, eval_rows: 300, mix: "18000 2-hop + 9000 1-hop", scripts: [wk_chains.py, wk_gen.py, wk_judge.py, wk_pools.py]}
  final_mix: {rows: 102654, eval_rows: 4030, sources: [MuSiQue (Opus 5.5 labels), HotpotQA, 2WikiMultiHopQA, MuSiQue unanswerable, rerank 8 languages, QASPER, Multi-Session Chat, WildChat]}
labels: {datasets_A_B: Qwen/Qwen3-14B-AWQ (saw the gold answer), final_mix: "human supporting facts, Claude Opus 5.5, Qwen3-14B + gpt-5.6-luna check"}
hardware: {gpu: RTX 3090 24GB, cloud: none}
weights_and_data:   # Hugging Face
  universal_chopper: {repo: wiiiktor/chopper_mmbert, folders: [mmbert-base/, mmbert-small/], trained_on: "base: 54k (A + B) then the 102,654-row final mix; small: 54k", files: ["encoder/", heads.safetensors, chopper_config.json]}
  integrated_chopper: {repo: wiiiktor/chopper_minicpm3, files: [permutation.safetensors, chopper_lora.safetensors, keep_head.safetensors, keeper.pt, perms_minicpm3.pt], base: openbmb/MiniCPM3-4B (unmodified; permutation applied at load)}
  datasets: {repo: wiiiktor/chopper_demo, type: dataset}
key_results:
  answer_in_kept: {mmbert_base_final: [0.55, 0.85, 0.69], mmbert_small: [0.47, 0.81, 0.74], minicpm3_slice: [0.47, 0.80, 0.69]}   # MuSiQue, HotpotQA, TriviaQA
  hop_study_qwen3_14b_correct: {all_20_paragraphs: [84, 28, 22, 12], chopper_notes: [83, 48, 45, 29], opus_5_5_notes: [90, 64, 55, 43]}   # 1-4 hops, MuSiQue's own 20 paragraphs, one cut
  musique_all_hops: {first_16: 0.62, plus_followup_question_search: 0.87}
  tool_call_loop_luna: {musique: 0.61, hotpotqa: 0.76, triviaqa: 0.74, first_16_only: [0.39, 0.78, 0.73]}
  memory_benchmarks: {rag: [0.51, 0.49], mmbert_chopper: [0.40, 0.43], note: "LoCoMo, LongMemEval-S; the 4B answering model is the limit", references: ["arXiv 2610.34073 (Memory Tax)", "arXiv 2610.26825 (MemT-1.0)"]}
caveats:
  - "Teacher fragments saw the answer: they are an upper bound, not a baseline."
  - "Dataset A is built from benchmarks: do not claim zero-shot results on them."
  - "Validation is 100 questions per dataset: differences under ~0.05 are noise."
```
