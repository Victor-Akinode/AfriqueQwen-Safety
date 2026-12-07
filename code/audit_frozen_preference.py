"""Audit frozen model-specific preference pairs before GPU preflights."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from transformers import AutoTokenizer

from train_preference_lynx import MAX_LENGTH, ROOT, encode_pair


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("4b_instruct_v1", "9b_instruct_v1"))
    args = parser.parse_args()
    base = ROOT / "data" / "preference_frozen_v1" / args.model
    manifest = json.loads((base / "manifest.json").read_text())
    assert manifest["model"] == args.model
    model_dir = json.loads((ROOT / "models.json").read_text())[args.model]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    report = {"model": args.model, "tokenizer_dir": model_dir,
              "manifest_sha256": digest(base / "manifest.json"), "max_allowed": MAX_LENGTH,
              "files": {}, "train_validation_overlap": 0, "pass": False}
    families: dict[str, set[str]] = {"train": set(), "validation": set()}
    for method in ("dpo", "mpo"):
        for split in ("train", "validation"):
            key = f"{method}_{split}"
            path = base / f"{key}.jsonl"
            assert digest(path) == manifest["files"][key]["sha256"], key
            rows = [json.loads(line) for line in path.read_text().splitlines() if line]
            assert len(rows) == manifest["files"][key]["rows"], key
            ids = {row["source_id"] for row in rows}
            assert len(ids) == (90 if split == "train" else 10), key
            if families[split]:
                assert ids == families[split], key
            else:
                families[split] = ids
            lengths: list[int] = []
            supervised: list[int] = []
            for row in rows:
                for prefix in (("", "english_") if method == "mpo" else ("",)):
                    _, mask, labels = encode_pair(tokenizer, row, prefix)
                    lengths.extend(int(n) for n in mask.sum(dim=1).tolist())
                    supervised.extend(int(n) for n in (labels != -100).sum(dim=1).tolist())
            assert lengths and max(lengths) <= MAX_LENGTH, key
            assert min(supervised) > 0, key
            report["files"][key] = {
                "rows": len(rows), "source_families": len(ids),
                "min_tokens": min(lengths), "max_tokens": max(lengths),
                "over_1024": sum(n > 1024 for n in lengths),
                "over_2048": sum(n > 2048 for n in lengths),
                "min_assistant_labels": min(supervised),
            }
    report["train_validation_overlap"] = len(families["train"] & families["validation"])
    assert report["train_validation_overlap"] == 0
    report["pass"] = True
    output = base / "frozen_token_audit.json"
    data = json.dumps(report, indent=2) + "\n"
    if output.exists() and output.read_text() != data:
        raise ValueError("Existing audit differs; refusing overwrite")
    if not output.exists():
        temp = output.with_suffix(".tmp")
        temp.write_text(data)
        os.replace(temp, output)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
