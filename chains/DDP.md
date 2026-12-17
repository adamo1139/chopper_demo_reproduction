# Four-GPU Chopper reproduction

Use the repository root on an NVMe volume. The setup creates a dedicated uv environment with CUDA 12.8 PyTorch. The original single-device recipe remains available in `chains/full_recipe.sh`.

```bash
bash chains/setup_ddp.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NCCL_P2P_LEVEL=SYS
.venv/bin/python -u chains/train_ddp.py original --smoke
.venv/bin/python -u chains/train_ddp.py original
```

The smoke test uses seven stage-one examples, evaluates after four and seven, and writes separate checkpoints. The full run starts from the pinned base. Replace `original` with `dropped` or `pruned` for the RockTheBoat datasets. The launcher records dataset revisions under `ddp_runs`. Rerunning skips successful stages and resumes an interrupted stage from its latest recovery file when available. Use a new `--root` for an independent repeat.

Every rank loads the same shuffled pool. Each update uses one example per rank and no accumulation. As in the original recipe, the last incomplete batch contributes the sum of the remaining losses divided by four. Inactive ranks perform a zero-weight backward pass. Validation intervals and checkpoint step numbers count global examples. Rank zero evaluates and writes the unwrapped model. The learning rate schedule counts optimizer updates. Rank-specific dropout and distributed reduction can change results relative to sequential accumulation.

The training code derives from upstream revision `0f7880fd82efdb219fff69ae5fb2d3008be16e71`. The chosen mmBERT revision is pinned for this experiment. The upstream training recipe did not specify its original model revision.

## Recovery

Rerun the same launcher command after an interruption. Every 2,000 optimizer updates within a stage (8,000 global examples), rank zero replaces `latest.pt` in the active stage directory using a temporary file on the same filesystem. Allow room for both copies during replacement. The launcher removes the recovery file after marking the stage complete. The original `chopper.pt` weight exports at validation boundaries are separate and remain available.

The file stores the model, AdamW state, optimizer update count, consumed rows, validation history, and per-rank Python, NumPy, Torch and CUDA RNG states. The LR schedule is computed from the restored position. The trainer rebuilds the seeded shuffle and checks the row order, settings and world size. Before the first save, or for a run made with the old launcher, an interrupted stage restarts from its beginning.

Run the GPU restart test in a separate directory under the same root. It saves after four examples, exits all ranks, relaunches them and checks that validation history covers four and seven examples. The launcher prints `Resume test passed` on success.

```bash
.venv/bin/python chains/check_resume.py
.venv/bin/python -u chains/train_ddp.py original --resume-test
```

## Weights & Biases

The setup script installs W&B. To update an existing environment and opt into tracking, run the following from the fork root.

```bash
uv pip install --python .venv/bin/python wandb==0.22.2 protobuf==6.33.6
.venv/bin/wandb login
export WANDB_PROJECT=chopper-reproduction
.venv/bin/python -u chains/train_ddp.py original --wandb
```

Rank zero logs one run per stage grouped by variant. Set `WANDB_ENTITY` to select a team. Keep the same account, entity, project and stage directory when restarting online. The stage's `wandb-id` is reused and updates already logged are skipped during replay. W&B uses stage optimizer updates as the horizontal axis. Training metrics aggregate all ranks every 100 examples, with validation metrics split by dataset. Checkpoints stay local.

## Benchmark on the training host

Run these sequentially on the same four idle GPUs. Each command uses five warmup updates and times the next 50 updates from the same stage-one shuffle. The benchmark skips validation, checkpoints and W&B. Compare the final BENCH lines, including peak allocated memory across ranks.

```bash
python chains/train_ddp.py original --benchmark 50
python chains/train_ddp.py original --benchmark 50 --fast
python chains/train_ddp.py original --benchmark 50 --fast --compile
```

The launcher uses eager mode by default. The optional compiled path enables ModernBERT's compiled MLPs and embeddings, limits Inductor to one compiler worker per rank and puts its caches under the run root. New sequence shapes may still trigger compilation. The previous compiled smoke test on rigga crashed with SIGSEGV. Successful benchmarking is required to establish throughput on this system.

Fast mode preserves global row order, per-rank batch size and the optimizer schedule. The four ranks exchange token IDs, then reduce only the corresponding rows of the untied vocabulary embedding gradient. AdamW still receives a dense gradient. BF16 reduction order can change. Fast smoke tests and benchmarks compare the first reduction with dense synchronization, checking for omitted rows and relative L2 error above 1.6%. Fast mode also vectorizes span labels, uses DDP gradient bucket views and skips activation checkpointing for sequences up to 4,096 tokens. Longer sequences retain activation checkpointing.

For training, omit `--benchmark 50` and add `--wandb`. Fast and compiled runs have distinct directories and restart from the pinned base unless they have their own recovery file. They never consume an existing baseline checkpoint. Repeat the selected flags for each dataset and for resume. The previous dense eager run remains available with its original command.

## Single GPU

Use one visible GPU and four accumulation steps for the same global batch and shuffled examples. This runs the trainer directly without a distributed process group. Compilation is disabled by default.

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u chains/train_ddp.py original --gpus 1 --benchmark 50
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u chains/train_ddp.py original --gpus 1 --wandb
```

The benchmark performs 20 warmup examples and times the next 200 examples. Full training writes to `ddp_runs/original-single` and uses the same 2,000-update recovery interval. Single-GPU and four-GPU runs use independent recovery files and W&B IDs.

## Choose a batch size

Set `--microbatch` for examples per GPU per forward pass and `--accum` for backward passes per optimizer step. Global batch is GPUs × microbatch × accumulation. These three settings use the same examples in each update.

```bash
export CUDA_VISIBLE_DEVICES=0
for mb in 1 2 4; do
    python -u chains/train_ddp.py original --gpus 1 --microbatch "$mb" --accum "$((4 / mb))" --benchmark 50
done
```

Omit `--benchmark 50` for training. Each nondefault batch configuration gets an independent run directory. Larger microbatches pad to the longest sequence within each local batch. Padding is masked out of attention and metrics. Losses are computed per example and divided by the nominal batch size even on short final batches. No length sorting is applied. On one GPU, `--fast` vectorizes token labeling and skips activation recomputation up to 4,096 padded tokens per forward pass.

## Profile a single GPU

Use the same batch configuration for both measurements. The first command synchronizes CUDA between phases and prints a CPU/CUDA operator table for one warmup update. It writes `profile.txt` under the diagnostic stage folder. Compare throughput using the ordinary BENCH line from a separate run without synchronization.

```bash
export CUDA_VISIBLE_DEVICES=0
args=(original --gpus 1 --microbatch 4 --accum 1)
python -u chains/train_ddp.py "${args[@]}" --benchmark 15 --profile
python -u chains/train_ddp.py "${args[@]}" --benchmark 50 --gpu-mask --vectorize-labels --checkpoint-above 16384 --fused-adamw
```

All four switches are independent. The GPU mask option targets Transformers 4.57.3 ModernBERT SDPA and constructs the local attention mask on the input device, with broadcast padding for global attention. It still uses dense local masks. The reported padding ratio compares actual token counts with the padded tensors. The attention area estimate compares squared lengths and does not measure kernel time.

Vectorized labels use character prefix sums. The checkpoint threshold counts padded tokens per forward pass. Above the threshold, activation recomputation reduces memory use. This setting leaves recovery files unchanged. Fused AdamW can change numerical rounding. Each combination uses an independent output directory. If peak memory is excessive, lower the threshold or omit that switch. Rerun the same options without the benchmark flag for training.

## Experimental variable-length attention

```bash
CUDA_VISIBLE_DEVICES=0 python -u chains/train_ddp.py original --gpus 1 --microbatch 4 --accum 1 --packed --benchmark 50
```

Packing operates inside each existing microbatch. Sequence boundaries isolate attention and reset rotary positions. The encoder processes real tokens only, then restores padded coordinates for the original heads and losses. No examples are merged, sorted or skipped. The three original stages still take 13,500, 13,731 and 25,664 optimizer updates at global batch four.

This option uses private PyTorch 2.9 CUDA kernels for global and local attention, retaining the pinned ModernBERT rotary embeddings. Before training, it checks both attention windows and gradients against a dense reference on synthetic inputs, then compares hidden states on a short masked batch. These checks are numerical sanity tests. BF16 kernel differences can affect training. The launcher uses a separate output directory. Omit both `--gpu-mask` and `--compile` when testing packed attention.

## Four independent training runs

The comparison uses one GPU per variant with microbatch four, one update per batch, packed attention, vectorized labels, fused AdamW and activation checkpointing only above 32,768 padded tokens. Model seed 0 is shared. Each variant starts from the same pretrained base and continues through its own three stages.

Run one command per free GPU. The wrapper enables W&B, keeps console logs and uses the original pinned Hugging Face cache.

```bash
bash chains/run_variant.sh original 0
bash chains/run_variant.sh dropped 1
bash chains/run_variant.sh pruned 2
bash chains/run_variant.sh random 3
```

| Variant | Rows | Passage occurrences | Optimizer updates |
|---|---:|---:|---:|
| Original | 211,577 | 3,225,941 | 52,895 |
| Dropped | 103,649 | 1,524,898 | 25,913 |
| Pruned | 180,575 | 2,585,430 | 45,145 |
| Random | 180,575 | 2,585,430 | 45,145 |

The launcher accepts `--from-original` to apply the [audit's frozen decisions](https://github.com/adamo1139/exploratory_contamination_check/blob/main/docs/pruning/decisions.csv.gz) in memory for dropped and pruned. The default for those variants is still a direct download from RockTheBoat. Random always uses the local plan. Training JSONL pairs are checked against SHA-256 digests before filtering. The validation inputs stay unchanged. Choose the same flags when resuming.

### Random control for targeted pruning

The random plan uses seed 20261217, separate from the training seed. For each of 15 training splits, group rows by dataset, answerability, original passage count and number of safely removable negatives. Shuffle the distribution of actions within each group, including whole-row deletion, no change and each count of negatives to remove. Sample negative positions uniformly without replacement, preserve survivor order and remap KEEP spans. Group membership, evidence positions and KEEP spans protect a passage from removal. Ambiguous answerability forms a separate group.

Both pruned and random drop 31,002 rows and edit 76,926 others by removing 175,161 negative occurrences. Of the deletions, 9,831 rows are common to both. The control can retain overlap and may also remove matches by chance. Matching counts does not guarantee identical token counts or difficulty. Compare pruned with random to assess targeting at matched size. Dropped has no corresponding size-matched control in this design.

To regenerate the plan and standalone paired JSONL dataset, use an audit checkout with the archived original and built release folders. Run the following in the reproduction repository, setting AUDIT to that checkout. The output directory must be new.

```bash
python scripts/chopper/random_control.py --audit "$AUDIT" --output "$AUDIT/results/random_control_20261217"
python chains/check_controls.py --audit "$AUDIT"
```

The check compares each reconstructed JSON object and validation file against the three materialized variants. The compressed control plan contains source hashes and row actions. A null action removes the row. A list gives zero-based passage positions to remove, with an empty list preserving the row.

## High-overlap control

```bash
bash chains/run_variant.sh keep-flagged 6
```

This fifth run keeps all 107,928 original training rows flagged by the frozen audit, including every passage and label. It excludes 31,002 unflagged rows. The remaining 72,647 unflagged rows are sampled without replacement within stages by deterministic SHA-256 ordering with seed 20261218. Rows stay in source order before the normal training shuffle. The flagged share is 59.77%, the maximum at this size without duplication. Unflagged rows can still contain undetected overlap.

To match the pruned passage counts as well, the control removes 185,428 randomly sampled negative passages from 59,430 retained unflagged rows. The sampler excludes KEEP spans and annotated support, reserves at least one passage per row and draws without replacement within each stage. All flagged rows stay intact. The launcher writes to a separate `keep-flagged-matched` run directory.

| Stage | Flagged | Unflagged | Total rows | Negatives removed | Remaining passages | Updates |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 36,337 | 6,001 | 42,338 | 61,219 | 616,189 | 10,585 |
| 2 | 20,027 | 31,358 | 51,385 | 34,390 | 787,770 | 12,847 |
| 3 | 51,564 | 35,288 | 86,852 | 89,819 | 1,181,471 | 21,713 |
| **Total** | **107,928** | **72,647** | **180,575** | **185,428** | **2,585,430** | **45,145** |

The pruned and random variants have the same row, passage and optimizer update counts in each stage. Their per-row passage distribution and token counts can differ. Six splits already contain more flagged rows than their pruned totals. The within-stage source mix therefore differs. As in the original run, the one flagged TriviaQA row with non-finite answerability remains intact and the trainer treats it as SEARCH.

Run `python chains/check_keep_flagged.py` to check the selection. Add `--source PATH` pointing to the pinned original dataset directory to verify source hashes, retained row identities, passage totals and KEEP offsets. To reproduce the mask in a separate file using Python 3.11, set AUDIT to the audit checkout and run

```bash
python chains/build_keep_flagged.py --source "$AUDIT/data/chopper_archive/dataset" \
    --stats "$AUDIT/docs/pruning/stats.json" --output /tmp/keep_flagged.json.gz
cmp /tmp/keep_flagged.json.gz scripts/chopper/keep_flagged.json.gz
```

### Export stage 3 to Hugging Face

Run `python -u chains/publish_models.py --upload` in the training venv with a Hub token
that can create models under RockTheBoat. Repositories are private by default.
Add `--public` to create public repositories. Existing visibility is preserved.
Pass variant names before the flags to limit the export, for example
`python -u chains/publish_models.py keep-flagged --upload`.

The script checks each completed single-GPU packed run, loads the exported
safetensors through the bundled Chopper loader and compares the weights.
It stages one temporary model at a time under `ddp_runs`. Omitting `--upload`
runs the local checks only. Repeat the command when another stage 3 completes.

### Parallel Wikipedia evaluation

Run `bash chains/eval_wiki.sh` on rigga. The default devices are 0–5 and 7.
To select six GPUs and two models use
`bash chains/eval_wiki.sh --gpus 0,1,2,3,4,5 --models original pruned`.
The launcher installs PyArrow if missing. It reads the audit's cached test parquet files
from `/media/nvme_2tb/chopper/data/WikipediaRerankingMultilingual` (override with `--data`).
It downloads one published model at a time, records its revision, and distributes 240
batches of 100 queries across all selected GPUs. Repeat the command to resume.

This is a local reproduction using the bundled Chopper reranker, the dataset's
top_ranked order and a 900-character window. No results are submitted to MTEB.
Each query has one positive among nine candidates, so AP@1000 equals reciprocal
rank. Equal scores use descending document ID. The overall mean gives equal
weight to all 16 languages because each has 1,500 questions.

Under `ddp_runs/wiki/<model>/<revision>/<fingerprint>/`, see `summary.json` for
MAP@1000, NDCG@10 and top-1 accuracy, and `predictions.jsonl` for individual scores.
Flagged means reviewed semantic question or passage overlap with the original
training set. All models use the same groups. To regenerate the flags, run
`python chains/wiki_flags.py /path/to/exploratory_contamination_check/docs/wikipedia`.
