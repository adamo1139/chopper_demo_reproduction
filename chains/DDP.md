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
