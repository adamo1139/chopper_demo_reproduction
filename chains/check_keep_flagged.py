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
            plan = rc.matched_plan(name)
            assert all(plan[i] == [] for i in flags)
            assert {i for i, action in enumerate(plan) if action is None} == omitted[
                name
            ]
            stats["removed"] += sum(len(action) for action in plan if action)
            stats["edited"] += sum(bool(action) for action in plan)
            if source:
                ctx = source / names[name]
                qw = ctx.with_name(name.replace("ctx_", "qw_"))
                labels = {rc.key(l): l for l in rc.read(qw)}
                rows = [(c, labels.pop(rc.key(c))) for c in rc.read(ctx)]
                assert not labels
                selected = rc.control_rows(rows, ctx, qw, "keep-flagged")
                for i, (c, l) in zip(sorted(kept), selected, strict=True):
                    old, label = rows[i]
                    if i in flags:
                        assert c is old and l is label
                    assert rc.key(old) == rc.key(c) == rc.key(l)
                    assert len(c["passages"]) == len(old["passages"]) - len(plan[i])
                    for (k, a, b), (j, x, y) in zip(
                        l["spans"], label["spans"], strict=True
                    ):
                        assert (a, b) == (x, y) and c["passages"][k] is old["passages"][
                            j
                        ]
                    stats["passages"] += len(c["passages"])
                del rows, selected
        if source:
            assert stats["passages"] == [616189, 787770, 1181471][stage - 1]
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
    assert totals["removed"] == 185428
    print("Total", dict(totals), rc.exclusion_digest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    check(parser.parse_args().source)
