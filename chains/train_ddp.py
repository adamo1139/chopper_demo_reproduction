"""Run the three universal Chopper stages on one or four GPUs with configurable batching."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE_REV = "c5955035435e2bf121cde7f3c8863ef52ff35d82"
DATA_REV = "e9955f283acb389c6f7774621c1c60cca3aa27c2"
STAGES = [
    ("train,train2,train3,wtrain", "val", 4500, []),
    ("rrfull", "val", 9000, ["--keep-w", "0.15"]),
    (
        "cm8k,rrfull20,rrfull20b,mqu,mhtrain2,mhret,hpq,w2,qasper,msc",
        "hs",
        26000,
        [
            "--keep-w",
            "0.15",
            "--lr-shape",
            "flat-anneal",
            "--anneal",
            "0.25",
            "--pred-thr",
            "0.5",
            "--merge-gap",
            "5",
            "--min-run",
            "4",
        ],
    ),
]


def files():
    for split in [
        "train",
        "train2",
        "train3",
        "val",
        "wtrain",
        "rrfull",
        *STAGES[2][0].split(","),
        "hs",
    ]:
        folder = {
            "train": "benchmark_chains",
            "train2": "benchmark_chains",
            "train3": "benchmark_chains",
            "val": "benchmark_chains",
            "wtrain": "wikipedia_chains",
            "rrfull": "rerank_set",
            "hs": "final_mix/val",
        }.get(split, "final_mix/train")
        for prefix in ("ctx", "qw"):
            yield f"{folder}/{prefix}_{split}.jsonl"


def command(stage, flat, base, run, smoke, gpus=4, microbatch=1, accum=None):
    accum = accum if accum is not None else max(1, 4 // (gpus * microbatch))
    batch = gpus * microbatch * accum
    splits, val, interval, extra = STAGES[stage - 1]
    cmd = [
        sys.executable,
        *(
            ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4"]
            if gpus == 4
            else []
        ),
        str(ROOT / "scripts/chopper/mm_train.py"),
        str(flat),
        str(run / f"s{stage}"),
        "--base",
        str(base),
        "--train-splits",
        splits,
        "--val-split",
        val,
        "--accum",
        str(accum),
        "--microbatch",
        str(microbatch),
        "--eval-every",
        str(batch if smoke else interval),
        *extra,
    ]
    if stage > 1:
        cmd.extend(["--init", str(run / f"s{stage - 1}" / "chopper.pt")])
    if smoke:
        cmd.extend(["--smoke", str(max(2, 2 * batch - 1))])
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variant", choices=["original", "pruned", "dropped", "random", "keep-flagged"]
    )
    tests = parser.add_mutually_exclusive_group()
    tests.add_argument("--smoke", action="store_true")
    tests.add_argument(
        "--resume-test",
        action="store_true",
        help="Restart after the first smoke update",
    )
    parser.add_argument(
        "--wandb", action="store_true", help="Track each stage on rank zero"
    )
    parser.add_argument("--root", type=Path, default=ROOT / "ddp_runs")
    tests.add_argument(
        "--benchmark",
        type=int,
        metavar="UPDATES",
        help="Time stage one without saving or evaluating, after five warmup updates",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Reduce only active vocabulary rows and limit activation recomputation",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable ModernBERT compiled embeddings and MLPs",
    )
    parser.add_argument("--gpus", type=int, choices=(1, 4), default=4)
    parser.add_argument(
        "--microbatch", type=int, default=1, help="Examples per GPU per forward pass"
    )
    parser.add_argument(
        "--accum",
        type=int,
        help="Gradient accumulation steps, defaults to global batch four when possible",
    )
    sys.path.insert(0, str(ROOT / "scripts/chopper"))
    import perf_options

    perf_options.add_options(parser)
    parser.add_argument(
        "--from-original",
        action="store_true",
        help="Apply frozen filters to the original cache instead of downloading filtered splits",
    )
    args = parser.parse_args()
    overlay = args.variant in ("random", "keep-flagged") or (
        args.from_original and args.variant in ("dropped", "pruned")
    )
    if args.profile and (args.gpus != 1 or not args.benchmark):
        parser.error("--profile requires --gpus 1 --benchmark UPDATES")
    if args.checkpoint_above is not None and args.checkpoint_above < 0:
        parser.error("--checkpoint-above must be nonnegative")
    if args.packed and (args.gpu_mask or args.compile):
        parser.error("--packed replaces --gpu-mask and requires eager mode")
    opts = perf_options.flags(args)
    if args.microbatch < 1 or (args.accum is not None and args.accum < 1):
        parser.error("Batch sizes and accumulation must be positive")
    if args.accum is None:
        args.accum = max(1, 4 // (args.gpus * args.microbatch))
    batch = args.gpus * args.microbatch * args.accum
    if args.gpus > 1 and args.fast and args.accum != 1:
        parser.error("Active-row DDP reduction requires --accum 1")
    if args.gpus == 1:
        for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
            os.environ.pop(key, None)
    if args.benchmark is not None and (args.benchmark < 1 or args.wandb):
        parser.error("Use a positive benchmark length without --wandb")
    if args.resume_test:
        args.smoke = True
    import torch
    from huggingface_hub import HfApi, snapshot_download

    if torch.cuda.device_count() != args.gpus or not torch.cuda.is_bf16_supported():
        parser.error(
            f"Expose exactly {args.gpus} BF16 CUDA device(s) using CUDA_VISIBLE_DEVICES"
        )
    root = args.root.resolve()
    suffix = "-resume-test" if args.resume_test else "-smoke" if args.smoke else ""
    if args.benchmark:
        suffix = "-bench" if args.fast else "-bench-base"
    run = root / (
        args.variant
        + ("-matched" if args.variant == "keep-flagged" else "")
        + ("-single" if args.gpus == 1 else "")
        + (
            f"-mb{args.microbatch}-a{args.accum}"
            if args.microbatch != 1 or batch != 4
            else ""
        )
        + suffix
        + ("-fast" if args.fast else "")
        + ("-compiled" if args.compile else "")
    )
    if opts:
        run = run.with_name(run.name + "-" + "-".join(opts))
    if args.profile:
        run = run.with_name(run.name + "-profile")
    # Subprocesses read these before importing Torch.
    if args.compile:
        for name in ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE"):
            os.environ.pop(name, None)
        os.environ.update(
            PYTHONFAULTHANDLER="1",
            TORCHINDUCTOR_COMPILE_THREADS="1",
            TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"),
            TRITON_CACHE_DIR=str(root / "triton"),
        )
    else:
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
    manifest = run / "run.json"
    if args.variant == "original" or overlay:
        repo, revision = "wiiiktor/chopper_demo", DATA_REV
    else:
        repo = "RockTheBoat/chopper_wikimulti_decontaminated_" + args.variant
        revision = (
            json.loads(manifest.read_text())["revision"]
            if manifest.exists()
            else HfApi().dataset_info(repo).sha
        )
    base = root / "base" / BASE_REV
    snapshot_download(
        "jhu-clsp/mmBERT-base",
        revision=BASE_REV,
        local_dir=base,
        allow_patterns=["*.json", "pytorch_model.bin"],
    )
    data = root / "data" / ("original" if overlay else args.variant) / revision
    snapshot_download(
        repo,
        repo_type="dataset",
        revision=revision,
        local_dir=data,
        allow_patterns=list(files()),
        max_workers=3,
    )
    flat = data / "flat"
    flat.mkdir(exist_ok=True)
    for name in files():
        src = data / name
        dst = flat / src.name
        if not src.is_file():
            raise FileNotFoundError(src)
        if not dst.is_symlink():
            dst.symlink_to(src)
        if dst.resolve() != src.resolve():
            raise ValueError(dst)
    run.mkdir(exist_ok=True)
    config = dict(
        dataset=repo,
        revision=revision,
        base=BASE_REV,
        world=args.gpus,
        torch=torch.__version__,
        smoke=args.smoke,
    )
    if overlay:
        import random_control

        plan = (
            random_control.PLAN if args.variant == "random" else random_control.TARGET
        )
        config.update(
            filter_variant=args.variant, filter_sha256=random_control.digest(plan)
        )
        if args.variant == "random":
            config["control_seed"] = random_control.SEED
        elif args.variant == "keep-flagged":
            config["control_seed"] = random_control.KEEP_FLAGGED_SEED
            config["exclusion_sha256"] = random_control.exclusion_digest()
            config["passage_mask_sha256"] = random_control.digest(
                random_control.KEEP_MASK
            )
    if args.microbatch != 1 or batch != 4:
        config.update(microbatch=args.microbatch, accum=args.accum)
    if opts:
        config["performance"] = opts
    if args.compile:
        config["compile"] = True
    if args.fast:
        config["fast"] = True
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise RuntimeError("Run settings changed. Choose a fresh --root.")
    if not manifest.exists():
        manifest.write_text(json.dumps(config, indent=2))
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("NCCL_P2P_LEVEL", "SYS")
    os.environ["PYTHONUNBUFFERED"] = "1"
    for stage in range(1, 2 if args.smoke else 4):
        folder = run / f"s{stage}"
        done = folder / "complete"
        latest = folder / "latest.pt"
        if done.exists() and (folder / "chopper.pt").is_file():
            latest.unlink(missing_ok=True)
            print("Already completed", folder)
            continue
        cmd = command(
            stage, flat, base, run, args.smoke, args.gpus, args.microbatch, args.accum
        )
        if overlay:
            cmd.extend(["--filter-variant", args.variant])
        cmd.extend("--" + opt for opt in opts)
        if args.profile:
            cmd.append("--profile")
        if args.compile:
            cmd.append("--compile")
        if args.fast:
            cmd.append("--fast")
        if args.benchmark:
            subprocess.run([*cmd, "--benchmark", str(args.benchmark)], check=True)
            return
        cmd.extend(["--resume-every", "1" if args.resume_test else "2000"])
        if args.wandb:
            cmd.append("--wandb")
        if args.resume_test and not latest.exists():
            subprocess.run([*cmd, "--stop-after-save"], check=True)
            if not latest.is_file():
                raise RuntimeError("Missing recovery state")
        print("Running", *cmd, flush=True)
        subprocess.run(cmd, check=True)
        if not (folder / "chopper.pt").is_file():
            raise RuntimeError("Missing checkpoint")
        if args.resume_test:
            history = json.loads((folder / "evals.json").read_text())
            if [x["step"] for x in history] != [
                batch,
                max(2, 2 * batch - 1),
            ] or "Resumed " not in (folder / "train.log").read_text():
                raise RuntimeError("Smoke run did not resume correctly")
            print("Resume test passed")
        done.touch()
        latest.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
