"""Shared launcher/trainer controls for isolated performance experiments."""


def add_options(parser):
    parser.add_argument(
        "--packed",
        action="store_true",
        help="Run the pinned mmBERT layers with variable-length CUDA FlashAttention",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Synchronize and profile one GPU during --benchmark",
    )
    parser.add_argument(
        "--gpu-mask",
        action="store_true",
        help="Build ModernBERT attention masks directly on GPU",
    )
    parser.add_argument(
        "--fused-adamw", action="store_true", help="Use PyTorch fused AdamW"
    )
    parser.add_argument(
        "--checkpoint-above",
        type=int,
        metavar="TOKENS",
        help="Recompute activations only above this many padded tokens per forward",
    )
    parser.add_argument(
        "--vectorize-labels",
        action="store_true",
        help="Vectorize span labeling without changing DDP communication",
    )


def flags(args):
    opts = [
        name
        for name in ("gpu-mask", "fused-adamw", "vectorize-labels", "packed")
        if getattr(args, name.replace("-", "_"))
    ]
    if args.checkpoint_above is not None:
        opts.append(f"checkpoint-above={args.checkpoint_above}")
    return opts
