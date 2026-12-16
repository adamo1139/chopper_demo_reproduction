# Four-GPU Chopper reproduction

Use the repository root on an NVMe volume. The setup creates a dedicated uv environment with CUDA 12.8 PyTorch. The original single-device recipe remains available in `chains/full_recipe.sh`.

```bash
bash chains/setup_ddp.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NCCL_P2P_LEVEL=SYS
.venv/bin/python -u chains/train_ddp.py original --smoke
.venv/bin/python -u chains/train_ddp.py original
```

The smoke test uses seven stage-one examples, evaluates after four and seven, and writes separate checkpoints. The full run starts from the pinned base. Replace `original` with `dropped` or `pruned` for the RockTheBoat datasets. The launcher records dataset revisions under `ddp_runs`. Rerunning skips successful stages and starts an interrupted stage from its beginning. Use a new `--root` for an independent repeat.

Every rank loads the same shuffled pool. Each update uses one example per rank and no accumulation. As in the original recipe, the last incomplete batch contributes the sum of the remaining losses divided by four. Inactive ranks perform a zero-weight backward pass. Validation intervals and checkpoint step numbers count global examples. Rank zero evaluates and writes the unwrapped model. The learning rate schedule counts optimizer updates. Rank-specific dropout and distributed reduction can change results relative to sequential accumulation.

The training code derives from upstream revision `0f7880fd82efdb219fff69ae5fb2d3008be16e71`. The chosen mmBERT revision is pinned for this experiment. The upstream training recipe did not specify its original model revision.
