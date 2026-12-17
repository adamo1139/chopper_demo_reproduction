"""Generate and apply a size-matched random control for the Chopper audit."""

import argparse
import csv
from functools import lru_cache
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil

PLAN = Path(__file__).with_name("random_control.json.gz")
SEED = 20261217
KEEP_FLAGGED_SEED = 20261218


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(row):
    return row["dataset"], row["row"]


def eligible(ctx, label):
    ps = ctx["passages"]
    marked = {i for i, _, _ in label["spans"]}
    support = {pos for g in ctx["groups"] for pos in g}
    if ctx["allin"] not in (0, 1) or (
        ctx["allin"] == 1 and not (marked or any(p.get("group", -1) >= 0 for p in ps))
    ):
        return []
    return [
        i
        for i, p in enumerate(ps)
        if i not in marked and p.get("group") == -1 and p["pos"] not in support
    ]


def group(ctx, label):
    return (
        ctx["dataset"],
        str(ctx["allin"]),
        len(ctx["passages"]),
        len(eligible(ctx, label)),
    )


def apply(rows, plan):
    if len(rows) != len(plan):
        raise ValueError("Control input length mismatch")
    result = []
    for (ctx, label), remove in zip(rows, plan):
        if remove is None:
            continue
        if key(ctx) != key(label):
            raise ValueError("Mismatched control labels")
        if remove:
            ps = ctx["passages"]
            if (
                len(set(remove)) != len(remove)
                or len(ps) <= len(remove)
                or not set(remove) <= set(eligible(ctx, label))
            ):
                raise ValueError("Unsafe control edit")
            indices = [i for i in range(len(ps)) if i not in remove]
            mapping = {i: j for j, i in enumerate(indices)}
            ctx = dict(ctx, passages=[ps[i] for i in indices])
            label = dict(
                label, spans=[[mapping[i], a, b] for i, a, b in label["spans"]]
            )
        result.append((ctx, label))
    return result


TARGET = PLAN.with_name("target_decisions.csv.gz")


@lru_cache(maxsize=1)
def frozen():
    with gzip.open(PLAN, "rt") as stream:
        return json.load(stream)["splits"]


@lru_cache(maxsize=1)
def targets():
    result = defaultdict(dict)
    with gzip.open(TARGET, "rt") as stream:
        for record in csv.DictReader(stream):
            name = Path(record["file"]).name
            line = int(record["line"]) - 1
            if line in result[name]:
                raise ValueError(f"Duplicate target decision {name} {line}")
            result[name][line] = (
                list(map(int, record["indices"].split()))
                if record["decision"] == "edit"
                else None
            )
    return result


def stage(name):
    if name in {
        "ctx_train.jsonl",
        "ctx_train2.jsonl",
        "ctx_train3.jsonl",
        "ctx_wtrain.jsonl",
    }:
        return 1
    if name == "ctx_rrfull.jsonl":
        return 2
    return 3


@lru_cache(maxsize=1)
def unflagged_exclusions():
    """Randomly remove only unflagged rows to meet each pruned stage size."""
    by_stage = defaultdict(list)
    quotas = Counter()
    excluded = {name: set() for name in frozen()}
    for name, split in frozen().items():
        n = len(split["plan"])
        flags = targets().get(name, {})
        if any(i < 0 or i >= n for i in flags):
            raise ValueError(f"Bad source coordinates in {name}")
        group = stage(name)
        quotas[group] += sum(action is None for action in flags.values())
        by_stage[group].extend((name, i) for i in range(n) if i not in flags)
    for group, candidates in by_stage.items():
        # Hash ordering is independent of file iteration order and Python RNG versions.
        def score(item):
            name, index = item
            return hashlib.sha256(
                f"{KEEP_FLAGGED_SEED}/{group}/{name}/{index + 1}".encode()
            ).digest()

        if quotas[group] > len(candidates):
            raise ValueError(f"Too many flagged rows in stage {group}")
        for name, i in sorted(candidates, key=score)[: quotas[group]]:
            excluded[name].add(i)
    return excluded


def exclusion_digest():
    return hashlib.sha256(
        json.dumps(
            {name: sorted(items) for name, items in unflagged_exclusions().items()},
            sort_keys=True,
        ).encode()
    ).hexdigest()


KEEP_MASK = PLAN.with_name("keep_flagged.json.gz")


@lru_cache(maxsize=1)
def matched_edits():
    with gzip.open(KEEP_MASK, "rt") as stream:
        data = json.load(stream)
    if data["exclusions"] != exclusion_digest() or set(data["edits"]) != set(frozen()):
        raise ValueError("Wrong row selection for the passage mask")
    return {
        name: {int(i): removed for i, removed in entries.items()}
        for name, entries in data["edits"].items()
    }


def matched_plan(name):
    omitted = unflagged_exclusions()[name]
    edits = matched_edits()[name]
    n = len(frozen()[name]["plan"])
    if (
        set(edits) & omitted
        or (set(edits) | omitted) & targets()[name].keys()
        or any(i < 0 or i >= n for i in edits)
    ):
        raise ValueError("Invalid high-overlap plan")
    return [None if i in omitted else edits.get(i, []) for i in range(n)]


def control_rows(rows, ctx_path, qw_path, variant):
    split = frozen()[ctx_path.name]
    if digest(ctx_path) != split["ctx"] or digest(qw_path) != split["qw"]:
        raise ValueError("Filtering requires the pinned original JSONL files")
    plan = split["plan"]
    if variant == "keep-flagged":
        return apply(rows, matched_plan(ctx_path.name))
    if variant in ("pruned", "dropped"):
        plan = [[] for _ in plan]
        for i, removed in targets().get(ctx_path.name, {}).items():
            plan[i] = removed if variant == "pruned" else None
    elif variant != "random":
        raise ValueError(variant)
    return apply(rows, plan)


def sample(rows, retained, seed):
    # Shuffle counts within strata, never copying the actual negative indices.
    groups = defaultdict(list)
    for i, (c, l) in enumerate(rows):
        groups[group(c, l)].append(i)
    rng = random.Random(seed)
    plan = [None] * len(rows)
    for indices in groups.values():
        actions = sorted(
            len(rows[i][0]["passages"]) - retained[key(rows[i][0])]
            if key(rows[i][0]) in retained
            else -1
            for i in indices
        )
        rng.shuffle(actions)
        for i, k in zip(indices, actions):
            if k >= 0:
                plan[i] = sorted(rng.sample(eligible(*rows[i]), k))
    return plan


def read(path):
    with path.open() as f:
        yield from map(json.loads, f)


def build(audit, output, plan_path):
    archive = audit / "data/chopper_archive/dataset"
    ref = audit / "results/huggingface/chopper_wikimulti_decontaminated_pruned"
    checks = {
        n.removeprefix("dataset/"): h
        for h, n in (
            s.split(maxsplit=1)
            for s in (audit / "docs/pruning/source.sha256").read_text().splitlines()
        )
    }
    reference = json.loads((ref / "manifest.json").read_text())["sha256"]
    stats = json.loads((audit / "docs/pruning/stats.json").read_text())
    output.mkdir(exist_ok=False, parents=True)
    splits = {}
    totals = Counter()
    for name in sorted(stats):
        ctx = archive / name
        qw = archive / name.replace("ctx_", "qw_")
        for path in (ctx, qw):
            assert digest(path) == checks[str(path.relative_to(archive))]
        assert digest(ref / name) == reference[name]
        labels = {key(l): l for l in read(qw)}
        rows = [(c, labels.pop(key(c))) for c in read(ctx)]
        assert not labels
        retained = {key(c): len(c["passages"]) for c in read(ref / name)}
        assert len(retained) == stats[name]["edit"] + stats[name]["unchanged"]
        plan = sample(rows, retained, f"{SEED}/{name}")
        before = Counter((group(c, l), retained.get(key(c))) for c, l in rows)
        after = Counter(
            (group(c, l), None if rm is None else len(c["passages"]) - len(rm))
            for (c, l), rm in zip(rows, plan)
        )
        assert before == after
        result = apply(rows, plan)
        counts = Counter(
            input=len(rows),
            retained=len(result),
            dropped=len(rows) - len(result),
            edited=sum(bool(r) for r in plan),
            excised=sum(len(r) for r in plan if r),
            passages=sum(len(c["passages"]) for c, l in result),
            common_drops=sum(
                r is None and key(c) not in retained for (c, l), r in zip(rows, plan)
            ),
        )
        assert counts["passages"] == stats[name]["pruned_passages"]
        assert counts["excised"] == stats[name]["excised"]
        for c, l in result:
            assert all(
                0 <= i < len(c["passages"])
                and 0 <= a <= b <= len(c["passages"][i]["text"])
                for i, a, b in l["spans"]
            )
        totals.update(counts)
        assert ctx.name not in splits
        splits[ctx.name] = dict(
            ctx=checks[name],
            qw=checks[name.replace("ctx_", "qw_")],
            plan=plan,
            counts=dict(counts),
        )
        for j, path in enumerate((ctx, qw)):
            dest = output / path.relative_to(archive)
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open("w") as stream:
                for pair in result:
                    stream.write(
                        json.dumps(pair[j], ensure_ascii=False, allow_nan=False) + "\n"
                    )
        print(name, counts, flush=True)
        del rows, result
    for name in [
        "benchmark_chains/ctx_val.jsonl",
        "benchmark_chains/qw_val.jsonl",
        "final_mix/val/ctx_hs.jsonl",
        "final_mix/val/qw_hs.jsonl",
        "final_mix/val/hs_rows.json",
    ]:
        assert digest(archive / name) == checks[name]
        (output / name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(archive / name, output / name)
    print(totals)
    assert totals["retained"] == 180575 and totals["passages"] == 2585430
    payload = json.dumps(dict(seed=SEED, splits=splits), separators=(",", ":")).encode()
    plan_path.write_bytes(gzip.compress(payload, mtime=0))
    (output / "summary.json").write_text(
        json.dumps(
            dict(
                seed=SEED,
                plan_sha256=digest(plan_path),
                totals=totals,
                by_split={s: v["counts"] for s, v in splits.items()},
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=PLAN)
    args = parser.parse_args()
    build(args.audit, args.output, args.plan)
