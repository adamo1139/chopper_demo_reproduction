"""Local DDP recovery and optional rank-zero experiment metrics."""

import hashlib
import json
import os
from pathlib import Path
import random
import uuid

import numpy as np
import torch
import torch.distributed as dist


def atomic_save(payload, path):
    tmp = path.with_suffix(".tmp")
    try:
        with tmp.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def rng_state():
    kind, keys, pos, gaussian, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(kind, keys.tolist(), pos, gaussian, cached),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
    )


def restore_rng(state):
    random.setstate(state["python"])
    kind, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def signature(args, rows):
    # The paths include the pinned base and dataset revisions.
    settings = {
        k: v
        for k, v in vars(args).items()
        if k not in ("wandb", "resume_every", "stop_after_save")
    }
    # Preserve compatibility with original dense-reduction recovery files.
    settings.pop("benchmark", None)
    if not settings.get("filter_variant"):
        settings.pop("filter_variant", None)
    for name in (
        "profile",
        "packed",
        "gpu_mask",
        "fused_adamw",
        "vectorize_labels",
        "checkpoint_above",
    ):
        if not settings.get(name):
            settings.pop(name, None)
    if settings.get("microbatch") == 1:
        settings.pop("microbatch")
    if not settings.get("compile"):
        settings.pop("compile", None)
    if not settings.get("fast"):
        settings.pop("fast", None)
    order = hashlib.sha256()
    for c, _ in rows:
        order.update(json.dumps([c["dataset"], c["row"]]).encode())
    return dict(
        settings=settings,
        rows=len(rows),
        order=order.hexdigest(),
        torch=str(torch.__version__),
    )


def save(path, model, optimizer, signature, step, update, history, window):
    local = dict(rng=rng_state(), window=window)
    if dist.is_initialized():
        rank = dist.get_rank()
        states = [None] * dist.get_world_size() if rank == 0 else None
        dist.gather_object(local, states, dst=0)
    else:
        rank, states = 0, [local]
    if rank == 0:
        atomic_save(
            dict(
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                signature=signature,
                rows_seen=step,
                update=update,
                ranks=states,
                history=history,
            ),
            path,
        )
    if dist.is_initialized():
        dist.barrier(device_ids=[torch.cuda.current_device()])


def load(path, model, optimizer, signature, rank, world):
    # Load on host so the four ranks do not allocate another copy on GPU 0.
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    start = state["rows_seen"]
    if (
        state["signature"] != signature
        or len(state["ranks"]) != world
        or not 0 < start < signature["rows"]
        or start
        != state["update"]
        * world
        * signature.get("settings", {}).get("accum", 1)
        * signature.get("settings", {}).get("microbatch", 1)
    ):
        raise ValueError(f"Incompatible training state in {path}")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    local = state["ranks"][rank]
    restore_rng(local["rng"])
    return start, state["history"], local["window"]


def tracking(args, total, updates):
    import wandb

    folder = Path(args.out)
    run_id = folder / "wandb-id"
    if not run_id.exists():
        run_id.write_text(uuid.uuid4().hex)
    manifest = json.loads((folder.parent / "run.json").read_text())
    run = wandb.init(
        project=os.environ.get("WANDB_PROJECT") or "chopper-reproduction",
        id=run_id.read_text().strip(),
        resume="allow",
        dir=str(folder),
        group=folder.parent.name,
        name=f"{folder.parent.name}-{folder.name}",
        config={
            **manifest,
            "stage": folder.name,
            "rows": total,
            "updates": updates,
            "global_batch": args.world_size
            * args.accum
            * getattr(args, "microbatch", 1),
            "microbatch": getattr(args, "microbatch", 1),
            "accum": args.accum,
            "seed": args.seed,
            "lr": args.lr,
            "head_lr": args.head_lr,
            "schedule": args.lr_shape,
            "keep_w": args.keep_w,
            "max_len": args.max_len,
            "splits": args.train_splits,
        },
        save_code=False,
    )
    return run


def log_metrics(run, update, step, metrics):
    # Replayed updates may already be visible after a crash between saves.
    if run is not None and metrics and update >= run.step:
        run.log(dict(metrics, optimizer_step=update, rows_seen=step), step=update)
