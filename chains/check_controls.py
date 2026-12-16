"""Verify every cached transformation against independently stored JSONL files."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from train_ddp import files

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/chopper"))
from random_control import control_rows, digest, key, read


def verify(audit):
    base = audit / "data/chopper_archive/dataset"
    refs = {
        v: audit / "results/huggingface" / ("chopper_wikimulti_decontaminated_" + v)
        for v in ("pruned", "dropped")
    }
    refs["random"] = audit / "results/random_control_20261217"
    counts = Counter()
    for name in files():
        if "/ctx_" not in name:
            continue
        target = name.replace("ctx_", "qw_")
        if name.endswith(("_val.jsonl", "_hs.jsonl")):
            for ref in refs.values():
                for path in (name, target):
                    assert digest(base / path) == digest(ref / path)
            continue
        labels = {key(l): l for l in read(base / target)}
        rows = [(c, labels.pop(key(c))) for c in read(base / name)]
        assert not labels
        for variant, ref in refs.items():
            selected = control_rows(rows, base / name, base / target, variant)
            for pair, c, l in zip(
                selected, read(ref / name), read(ref / target), strict=True
            ):
                if pair != (c, l):
                    raise ValueError((variant, name, key(c)))
            counts[variant] += len(selected)
            del selected
        del rows
        print(name, "OK", flush=True)
    assert counts == dict(dropped=103649, pruned=180575, random=180575)
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    verify(parser.parse_args().audit)
