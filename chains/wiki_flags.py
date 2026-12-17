"""Freeze reviewed semantic flags from the audit repository's docs/wikipedia directory."""

import csv
import gzip
from pathlib import Path
import sys


def build(root):
    with (root / "combined.csv").open() as f:
        questions = {
            (r["language"], r["query_id"])
            for r in csv.DictReader(f)
            if r["retained_query"] == "True"
        }
    with (root / "passages/queries.csv").open() as f:
        flags = {
            (r["language"], r["qid"]): (
                int(r["relevant"]) > 0,
                int(r["distractors"]) > 0,
            )
            for r in csv.DictReader(f)
        }
    if (
        len(flags) != 24000
        or len(questions) != 110
        or not questions <= flags.keys()
        or sum(any(v) or k in questions for k, v in flags.items()) != 18253
    ):
        raise ValueError("Unexpected audit coverage")
    lines = [
        f"{lang},{qid},{int((lang,qid) in questions)},{int(pos)},{int(neg)}\n"
        for (lang, qid), (pos, neg) in sorted(flags.items())
    ]
    Path(__file__).with_suffix(".csv.gz").write_bytes(
        gzip.compress("".join(lines).encode(), mtime=0)
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
