"""Reproduce the passage mask from the frozen source rows and pruned totals."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
import sys
from train_ddp import files

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/chopper"))
import random_control as rc


def build(source, stats, output):
    candidates = defaultdict(list)
    counts, target = Counter(), Counter()
    for path in sorted(files()):
        name = Path(path).name
        if name not in rc.frozen():
            continue
        stage = rc.stage(name)
        target[stage] += stats[path]["pruned_passages"]
        ctx = source / path
        qw = ctx.with_name(name.replace("ctx_", "qw_"))
        split = rc.frozen()[name]
        if rc.digest(ctx) != split["ctx"] or rc.digest(qw) != split["qw"]:
            raise ValueError(f"Incorrect source {name}")
        labels = {rc.key(l): l for l in rc.read(qw)}
        flags = rc.targets()[name]
        skipped = rc.unflagged_exclusions()[name]
        rng = random.Random(f"{rc.KEEP_FLAGGED_SEED}/protect/{name}")
        for i, c in enumerate(rc.read(ctx)):
            lab = labels.pop(rc.key(c))
            if i in skipped:
                continue
            n = len(c["passages"])
            counts[stage] += n
            if i in flags:
                continue
            allowed = rc.eligible(c, lab)
            if len(allowed) == n and n:
                allowed.pop(rng.randrange(n))
            candidates[stage].extend((name, i, j) for j in allowed)
        assert not labels
    assert sum(target.values()) == 2585430
    edits = {name: defaultdict(list) for name in rc.frozen()}
    for stage in (1, 2, 3):
        needed = counts[stage] - target[stage]
        pool = candidates[stage]
        print(
            stage,
            counts[stage],
            target[stage],
            needed,
            "of",
            len(pool),
            "eligible negatives",
            flush=True,
        )
        if not 0 <= needed <= len(pool):
            raise ValueError(f"Cannot match stage {stage}")
        rng = random.Random(f"{rc.KEEP_FLAGGED_SEED}/negatives/{stage}")
        for name, i, j in rng.sample(pool, needed):
            edits[name][i].append(j)
    for split in edits.values():
        for indices in split.values():
            indices.sort()
    data = dict(exclusions=rc.exclusion_digest(), edits=edits)
    output.write_bytes(
        gzip.compress(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode(), mtime=0
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=rc.PLAN.with_name("keep_flagged.json.gz")
    )
    args = parser.parse_args()
    build(args.source, json.loads(args.stats.read_text()), args.output)
