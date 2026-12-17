"""Parallel independent reranking of the pinned WikipediaRerankingMultilingual test set."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "integrations/chopper-rag"
sys.path.insert(0, str(PACKAGE))
TASK = "WikipediaRerankingMultilingual"
REV = "803771c366038ed587b21e3d8fe25f8f73134fad"
RELEASE = "9b26726d3bc14d8382672b9e936f65747a36a7eb"
LANGS = "bg bn cs da de en fa fi hi it nl no pt ro sr sv".split()
MODELS = {
    "release": "wiiiktor/chopper-0.31B",
    **{
        k: "RockTheBoat/chopper-0.31B-" + k
        for k in ("original", "pruned", "random", "dropped", "keep-flagged-matched")
    },
}
SIZE = 100
OUT = ROOT / "ddp_runs/wiki"
FLAGS = Path(__file__).with_name("wiki_flags.csv.gz")


def records(data, lang, kind, fields):
    import pyarrow.parquet as pq

    files = sorted((data / f"{lang}-{kind}").glob("test*.parquet"))
    if not files:
        raise FileNotFoundError(f"{lang}-{kind} in {data}")
    for path in files:
        table = pq.ParquetFile(path)
        keys = [
            next(k for k in aliases.split() if k in table.schema_arrow.names)
            for aliases in fields
        ]
        for batch in table.iter_batches(columns=keys):
            for row in batch.to_pylist():
                yield tuple(row[k] for k in keys)


def load_language(data, lang):
    queries = {
        str(k): v
        for k, v in records(data, lang, "queries", ["_id id query-id query_id", "text"])
    }
    docs = {
        str(k): v
        for k, v in records(
            data, lang, "corpus", ["_id id corpus-id corpus_id", "text"]
        )
    }
    qfield = "query-id query_id qid"
    gold = {}
    for q, c, s in records(
        data,
        lang,
        "qrels",
        [qfield, "corpus-id corpus_id doc_id docid", "score relevance"],
    ):
        if float(s) > 0:
            if str(q) in gold:
                raise ValueError(f"Multiple positives for {lang}/{q}")
            gold[str(q)] = str(c)
    rows = []
    for q, ids in records(
        data, lang, "top_ranked", [qfield, "corpus-ids corpus_ids doc_ids"]
    ):
        q = str(q)
        ids = list(map(str, ids))
        if len(ids) != 9 or len(set(ids)) != 9 or gold[q] not in ids:
            raise ValueError(f"Unexpected candidates for {lang}/{q}")
        rows.append((lang, q, queries[q], ids, [docs[c] for c in ids], gold[q]))
    if (
        len(rows) != 1500
        or {r[1] for r in rows} != queries.keys()
        or len(queries) != 1500
        or queries.keys() != gold.keys()
    ):
        raise ValueError(f"Incomplete {lang} test set")
    return rows


def worker(devices):
    global model, current
    os.environ.update(
        CUDA_VISIBLE_DEVICES=devices.get(),
        USE_TF="0",
        TORCHDYNAMO_DISABLE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
    )
    current = model = None


def score(row, ranking):
    lang, q, _, ids, _, gold = row
    scores = {ids[i]: float(s) for i, s in ranking}
    if len(scores) != 9 or not all(map(math.isfinite, scores.values())):
        raise ValueError(f"Invalid scores for {lang}/{q}")
    # TREC breaks equal scores by descending document ID.
    rank = sorted(ids, key=lambda c: (scores[c], c), reverse=True).index(gold) + 1
    return dict(
        language=lang,
        qid=q,
        gold=gold,
        scores=scores,
        rank=rank,
        ap=1 / rank,
        ndcg10=1 / math.log2(rank + 1),
    )


def evaluate(folder, path, rows):
    global model, current
    if current != folder:
        from chopper_rag import Chopper

        model = None
        model = Chopper.from_pretrained(repo=str(folder), variant="base", device="cuda")
        current = folder
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for row in rows:
            print(json.dumps(score(row, model.rerank(row[2], row[4]))), file=f)
    tmp.replace(path)
    return len(rows)


def summarize(paths, flags, out):
    groups = {}
    seen = set()
    with (out / "predictions.jsonl.tmp").open("w") as f:
        for path in paths:
            for line in path.read_text().splitlines():
                r = json.loads(line)
                key = r["language"], r["qid"]
                if key in seen:
                    raise ValueError(f"Duplicate {key}")
                seen.add(key)
                question, pos, neg = flags[key]
                r.update(question=question, relevant=pos, distractor=neg)
                print(json.dumps(r), file=f)
                role = (
                    "both"
                    if pos and neg
                    else (
                        "relevant_only"
                        if pos
                        else "distractor_only" if neg else "neither_passage"
                    )
                )
                for group in (
                    "all",
                    key[0],
                    role,
                    "flagged" if any(flags[key]) else "unflagged",
                ):
                    groups.setdefault(group, []).append(
                        (r["ap"], r["ndcg10"], r["rank"] == 1)
                    )
    if seen != flags.keys():
        raise ValueError("Incomplete predictions")
    (out / "predictions.jsonl.tmp").replace(out / "predictions.jsonl")
    result = {
        k: dict(
            n=len(v), map_at_1000=mean(a), ndcg_at_10=mean(b), accuracy_at_1=mean(c)
        )
        for k, v in groups.items()
        for a, b, c in [zip(*v)]
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    from huggingface_hub import HfApi, snapshot_download

    from huggingface_hub.utils import RepositoryNotFoundError

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1,2,3,4,5,7")
    p.add_argument("--models", nargs="+", choices=MODELS)
    p.add_argument(
        "--data", type=Path, default=Path("/media/nvme_2tb/chopper/data") / TASK
    )
    args = p.parse_args()
    devices = args.gpus.split(",")
    if len(set(devices)) != len(devices) or not all(g.isdigit() for g in devices):
        p.error("Use distinct numeric GPU indices")
    OUT.mkdir(parents=True, exist_ok=True)
    import fcntl

    lock = (OUT / "eval.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with gzip.open(FLAGS, "rt") as f:
        flags = {(l, q): tuple(map(int, v)) for l, q, *v in csv.reader(f)}
    rows = [row for lang in LANGS for row in load_language(args.data, lang)]
    if {r[:2] for r in rows} != flags.keys():
        raise ValueError("Query IDs differ from the audit")
    fingerprint = hashlib.sha256(
        (PACKAGE / "chopper_rag/core.py").read_bytes() + Path(__file__).read_bytes()
    )
    for row in rows:
        fingerprint.update(json.dumps(row, ensure_ascii=False).encode())
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    for gpu in devices:
        queue.put(gpu)
    print("GPUs", devices, "queries per model", len(rows), flush=True)
    with ProcessPoolExecutor(
        len(devices), mp_context=ctx, initializer=worker, initargs=(queue,)
    ) as pool:
        for name in args.models or MODELS:
            repo = MODELS[name]
            try:
                revision = (
                    RELEASE if name == "release" else HfApi().model_info(repo).sha
                )
            except RepositoryNotFoundError:
                if args.models or name != "keep-flagged-matched":
                    raise
                print(
                    "Skipping unavailable",
                    repo,
                    "(missing or private). Rerun after upload.",
                )
                continue
            out = OUT / name / revision / fingerprint.hexdigest()[:16]
            out.mkdir(parents=True, exist_ok=True)
            print(name, repo, revision, out, flush=True)
            (out / "run.json").write_text(
                json.dumps(
                    dict(
                        repo=repo,
                        revision=revision,
                        dataset=TASK,
                        audit_revision=REV,
                        fingerprint=fingerprint.hexdigest(),
                    ),
                    indent=2,
                )
            )
            jobs = {
                out / f"{i:05}.jsonl": rows[i : i + SIZE]
                for i in range(0, len(rows), SIZE)
            }
            pending = {
                path: batch for path, batch in jobs.items() if not path.is_file()
            }
            if pending:
                with tempfile.TemporaryDirectory(dir=OUT) as tmp:
                    snapshot_download(
                        repo,
                        revision=revision,
                        local_dir=tmp,
                        allow_patterns=["mmbert-base/*", "config.json"],
                    )
                    done = len(rows) - sum(map(len, pending.values()))
                    futures = [
                        pool.submit(evaluate, tmp, path, batch)
                        for path, batch in pending.items()
                    ]
                    for future in as_completed(futures):
                        done += future.result()
                        if done % 1000 == 0:
                            print(name, done, "/", len(rows), flush=True)
            result = summarize(jobs, flags, out)
            print(
                name,
                "MAP@1000",
                *(
                    f"{k}={result[k]['map_at_1000']:.6f}"
                    for k in ("all", "flagged", "unflagged")
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
