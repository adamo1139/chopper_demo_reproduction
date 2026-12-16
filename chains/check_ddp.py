"""Model-free schedule checks. Run with python chains/check_ddp.py."""

from pathlib import Path
import sys
from train_ddp import command, files, STAGES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/chopper"))
from ddp_rows import batches

paths = list(files())
assert len(paths) == len(set(Path(p).name for p in paths)) == 34
for n in [
    1,
    2,
    3,
    4,
    7,
    54000,
    54923,
    102654,
    42338,
    51385,
    86852,
    17663,
    34896,
    51090,
]:
    seen = []
    for group in zip(*(batches(n, 4, rank) for rank in range(4)), strict=True):
        assert len({step for _, _, step in group}) == 1
        assert all(0 <= i < n for i, _, _ in group)
        seen.extend(i for i, active, _ in group if active)
        assert len(seen) == group[0][2]
    assert seen == list(range(n))
for stage, (splits, val, interval, _) in enumerate(STAGES, 1):
    for split in [*splits.split(","), val]:
        for prefix in ("ctx", "qw"):
            assert any(name.endswith(f"/{prefix}_{split}.jsonl") for name in paths)
    cmd = command(stage, Path("flat"), Path("base"), Path("run"), False)
    assert cmd[cmd.index("--accum") + 1] == "1"
    assert "--nproc-per-node=4" in cmd
    assert interval % 4 == 0
    assert ("--init" in cmd) == (stage > 1)
print("DDP row coverage and launch settings passed")

for stage in range(1, 4):
    cmd = command(stage, Path("flat"), Path("base"), Path("run"), False, 1)
    assert "torch.distributed.run" not in cmd and cmd[1].endswith("mm_train.py")
    assert cmd[cmd.index("--accum") + 1] == "4"
for size in (7, 54000, 54923, 102654):
    serial = [i for i, _, _ in batches(size, 1, 0)]
    parallel = zip(*(batches(size, 4, r) for r in range(4)), strict=True)
    for u, group in enumerate(parallel):
        assert serial[u * 4 : u * 4 + 4] == [i for i, active, _ in group if active]
print("Single GPU launch and optimizer batch ordering passed")
