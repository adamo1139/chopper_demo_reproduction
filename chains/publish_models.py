"""Export completed stage 3 runs one at a time. Upload only with --upload."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from train_ddp import ROOT, BASE_REV, STAGES

os.environ["USE_TF"] = "0"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
sys.path.insert(0, str(ROOT / "integrations/chopper-rag"))

RUNS = ROOT / "ddp_runs"
SUFFIX = "-single-mb4-a1-fused-adamw-vectorize-labels-packed-checkpoint-above=32768"
BASE = "jhu-clsp/mmBERT-base"
ARMS = {
    "original": (
        102654,
        "Full training set, retrained independently of the released checkpoint.",
    ),
    "dropped": (51090, "Remove every training row flagged by the audit."),
    "pruned": (
        86852,
        "Remove flagged rows when necessary and trim flagged negative passages where possible.",
    ),
    "random": (
        86852,
        "Random pruning control matched to the pruned training set. Flagged examples may remain.",
    ),
    "keep-flagged": (
        86852,
        "Retain every flagged row intact. Sample and trim unflagged rows to match the pruned row and passage counts per stage.",
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def export(run, variant, repo, out):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from safetensors.torch import save_file
    from chopper_rag import Chopper

    info = json.loads((run / "run.json").read_text())
    path = run / "s3/chopper.pt"
    step, description = ARMS[variant]
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    args = ck["args"]
    dataset = "wiiiktor/chopper_demo"
    if variant in ("pruned", "dropped") and not info.get("filter_variant"):
        dataset = "RockTheBoat/chopper_wikimulti_decontaminated_" + variant
    if (
        info["dataset"] != dataset
        or info["base"] != BASE_REV
        or info["smoke"]
        or ck["step"] != step
        or args["train_splits"] != STAGES[2][0]
        or args["recycle"]
        or args.get("filter_variant") != info.get("filter_variant")
        or info.get("filter_variant")
        != (
            variant
            if dataset == "wiiiktor/chopper_demo" and variant != "original"
            else None
        )
    ):
        raise ValueError(f"Unexpected run configuration for {path}")

    base = RUNS / "base" / BASE_REV
    folder = out / "mmbert-base"
    encoder = folder / "encoder"
    config = AutoConfig.from_pretrained(base, local_files_only=True)
    config.reference_compile = False
    config._name_or_path = BASE
    model = AutoModel.from_config(config).to(torch.bfloat16)
    model.load_state_dict(ck["enc"], strict=True)
    model.save_pretrained(encoder, safe_serialization=True)
    AutoTokenizer.from_pretrained(base, local_files_only=True).save_pretrained(encoder)
    heads = {
        f"{name}.{key}": value.float().contiguous()
        for name, src in (("keep", "keep"), ("decision", "dec"))
        for key, value in ck[src].items()
    }
    save_file(heads, folder / "heads.safetensors")
    decode = {k: args[k] for k in ("pred_thr", "merge_gap", "min_run")}
    write(
        folder / "chopper_config.json",
        dict(
            base=BASE,
            step=step,
            rows=step,
            decode=decode,
            decision={"0": "SEARCH", "1": "ANSWER"},
        ),
    )
    write(
        out / "config.json",
        dict(
            model_type="chopper",
            library="chopper-rag",
            default_variant="mmbert-base",
            variants={
                "mmbert-base": dict(base=BASE, params="0.31B", languages="multilingual")
            },
        ),
    )

    restored = Chopper.from_pretrained(
        repo=str(out), variant="base", device="cpu", dtype=torch.bfloat16
    )
    for expected, actual in (
        (ck["enc"], restored.encoder.state_dict()),
        (heads, restored.heads),
    ):
        if expected.keys() != actual.keys() or any(
            not torch.equal(v, actual[k]) for k, v in expected.items()
        ):
            raise ValueError(f"Weight round trip failed for {path}")

    (out / "README.md").write_text(
        f"""---
base_model: {BASE}
library_name: chopper-rag
datasets:
- {info['dataset']}
tags:
- reranker
- context-compression
---

# Chopper 0.31B reproduction · {variant}

{description} This is an independent reproduction of [Chopper](https://huggingface.co/wiiiktor/chopper-0.31B)
for a study of training and evaluation overlap. The [audit](https://github.com/adamo1139/exploratory_contamination_check)
focuses on WikipediaRerankingMultilingual. Coverage of other tasks is partial and undetected overlap may remain.

The [training recipe](https://github.com/adamo1139/chopper_demo_reproduction/blob/ddp-training/chains/DDP.md)
uses three stages with a global batch of four. The final stage processed {step:,} examples.
See `manifest.json` for the source revision, filtering settings and checksums.

Install `chopper-rag` and load the reranker with

```python
from chopper_rag import Chopper
model = Chopper.from_pretrained(repo="{repo}", variant="base")
```
"""
    )
    write(
        out / "manifest.json",
        dict(
            variant=variant,
            training=info,
            checkpoint_sha256=digest(path),
            sha256={
                str(p.relative_to(out)): digest(p)
                for p in out.rglob("*")
                if p.is_file()
            },
        ),
    )


def upload(api, repo, out, public):
    api.create_repo(repo, private=not public, exist_ok=True)
    remote = api.model_info(repo)
    if remote.private == public:
        raise ValueError(f"{repo} has different visibility. Leaving it unchanged.")
    files = {f.rfilename for f in remote.siblings} - {".gitattributes"}
    if files:
        if "manifest.json" in files:
            prior = api.hf_hub_download(repo, "manifest.json", revision=remote.sha)
            old = json.loads(Path(prior).read_text())
            new = json.loads((out / "manifest.json").read_text())
            if old["checkpoint_sha256"] == new["checkpoint_sha256"] and files == set(
                old["sha256"]
            ) | {"manifest.json"}:
                print("Already uploaded", repo, remote.sha)
                return
        raise RuntimeError(f"Refusing to overwrite {repo}")
    commit = api.upload_folder(
        repo_id=repo,
        folder_path=out,
        parent_commit=remote.sha,
        commit_message="Publish verified stage 3 Chopper weights",
    )
    print(f"https://huggingface.co/{repo} @ {commit.oid}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", default=list(ARMS))
    parser.add_argument("--upload", action="store_true")
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create public repositories (default private)",
    )
    args = parser.parse_args()
    if set(args.variants) - ARMS.keys():
        parser.error(f"Choose from {list(ARMS)}")
    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        print("Signed in as", api.whoami()["name"])
    for variant in args.variants:
        name = "keep-flagged-matched" if variant == "keep-flagged" else variant
        run = RUNS / (name + SUFFIX)
        if not (run / "s3/complete").is_file():
            print("Skipping unfinished or missing run", run)
            continue
        repo = "RockTheBoat/chopper-0.31B-" + name
        print("Checking", repo, flush=True)
        with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
            out = Path(tmp)
            export(run, variant, repo, out)
            print("Verified", repo, flush=True)
            if args.upload:
                upload(api, repo, out, args.public)


if __name__ == "__main__":
    main()
