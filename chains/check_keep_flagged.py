"""Verify retained row identities, stage sizes and optional source passages."""

import argparse
from collections import Counter
import math
from pathlib import Path
import sys
from train_ddp import STAGES, files

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/chopper"))
import random_control as rc


def check(source):
    groups = {
        f"ctx_{name}.jsonl": i
        for i, (splits, *_) in enumerate(STAGES, 1)
        for name in splits.split(",")
    }
    names = {Path(p).name: p for p in files()}
    assert set(groups) == set(rc.frozen()) == set(rc.targets())
    omitted = rc.unflagged_exclusions()
    totals = Counter()
    for stage in range(1, 4):
        stats = Counter()
        for name, group in groups.items():
            if group != stage:
                continue
            assert rc.stage(name) == stage
            n = len(rc.frozen()[name]["plan"])
            flags = set(rc.targets()[name])
            assert not flags & omitted[name]
            kept = set(range(n)) - omitted[name]
            assert flags <= kept
            stats.update(
                flagged=len(flags), unflagged=len(kept - flags), total=len(kept)
            )
            if source:
                ctx = source / names[name]
                qw = ctx.with_name(name.replace("ctx_", "qw_"))
                # Identity check on lightweight row markers through the trainer filter.
                assert rc.control_rows(
                    list(range(n)), ctx, qw, "keep-flagged"
                ) == sorted(kept)
                stats["passages"] += sum(
                    len(c["passages"]) for i, c in enumerate(rc.read(ctx)) if i in kept
                )
        assert stats["total"] == [42338, 51385, 86852][stage - 1]
        stats["updates"] = math.ceil(stats["total"] / 4)
        print(stage, dict(stats), flush=True)
        totals.update(stats)
    assert (
        totals["flagged"],
        totals["unflagged"],
        totals["total"],
        totals["updates"],
    ) == (107928, 72647, 180575, 45145)
    print("Total", dict(totals), rc.exclusion_digest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    check(parser.parse_args().source)
