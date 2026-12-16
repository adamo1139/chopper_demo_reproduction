"""Small synthetic checks, no model or GPU required."""

import argparse
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/chopper"))
import ddp_fast
import perf_options
from training_profile import Profile

for length in (1, 13, 65, 130):
    pos = torch.arange(length)
    valid = pos[None, :] < torch.tensor([length, max(1, length // 2)])[:, None]
    for dtype in (torch.float32, torch.bfloat16):
        keys, sliding = ddp_fast.gpu_masks(valid, dtype, 64)
        expected = torch.zeros(2, 1, length, length, dtype=dtype)
        expected.masked_fill_(~valid[:, None, None, :], torch.finfo(dtype).min)
        assert torch.equal(keys.expand_as(expected), expected)
        expected.masked_fill_(
            (pos[:, None] - pos[None, :]).abs() > 64, torch.finfo(dtype).min
        )
        assert torch.equal(sliding, expected)

parser = argparse.ArgumentParser()
perf_options.add_options(parser)
opts = parser.parse_args(
    [
        "--profile",
        "--gpu-mask",
        "--checkpoint-above",
        "16384",
        "--vectorize-labels",
        "--fused-adamw",
    ]
)
assert opts == parser.parse_args(
    ["--profile", *["--" + s for s in perf_options.flags(opts)]]
)
with (
    tempfile.TemporaryDirectory() as root,
    patch("torch.cuda.synchronize"),
    patch("torch.profiler.profile"),
):
    torch.profiler.profile.return_value.key_averages.return_value.table.return_value = (
        "ops"
    )
    p = Profile(Path(root) / "profile.txt")
    for update in range(7):
        for micro in range(2):
            p.begin(update, micro == 0)
            p.lengths([2, 4])
            p.mark("encode")
            p.end(micro == 1)
    assert p.tokens == 24 and p.slots == 32
    p.report(2, lambda text: None)
    assert "padding 25.0%" in p.path.read_text()
print("Mask equivalence, CLI, timing and padding checks passed")
