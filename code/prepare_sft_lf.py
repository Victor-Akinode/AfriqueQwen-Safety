"""Convert the frozen SFT release to LLaMA Factory ShareGPT without changing text."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "train": (83447, "1554c8cef04862cdce7cbd9bc83a66ce58f259ec6d76236234019366f39b7d27"),
    "validation": (4048, "7d5b840bd96cf7587b9c9c05aa6a9b5b4fa43a76cab9cfd0974d901ab9c007bd"),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data" / "sft")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "sft_lf_data")
    args = parser.parse_args()
    target = args.output_dir
    target.mkdir(exist_ok=True)
    report = {"source": {}, "converted": {}, "languages": {}, "format": "sharegpt"}
    for split, (expected_count, expected_sha) in EXPECTED.items():
        source = args.source_dir / f"{split}.jsonl"
        if digest(source) != expected_sha:
            raise ValueError(f"Frozen {split} SHA mismatch")
        output = target / f"{split}.jsonl"
        if output.exists():
            raise FileExistsError(output)
        temp = output.with_suffix(".jsonl.tmp")
        count = 0
        languages: collections.Counter[str] = collections.Counter()
        with source.open(encoding="utf-8") as src, temp.open("w", encoding="utf-8") as dst:
            for line in src:
                row = json.loads(line)
                messages = row.get("messages")
                if not messages:
                    messages = [
                        {"role": "user", "content": row["prompt"]},
                        {"role": "assistant", "content": row["response"]},
                    ]
                if not isinstance(messages, list) or len(messages) < 2:
                    raise ValueError(f"Invalid messages at {split}:{count + 1}")
                if messages[0]["role"] != "user" or messages[-1]["role"] != "assistant":
                    raise ValueError(f"Unexpected role boundary at {split}:{count + 1}")
                for i, msg in enumerate(messages):
                    if msg["role"] != ("user" if i % 2 == 0 else "assistant"):
                        raise ValueError(f"Unexpected role order at {split}:{count + 1}")
                    if not isinstance(msg["content"], str) or not msg["content"].strip():
                        raise ValueError(f"Empty message at {split}:{count + 1}")
                converted = {
                    "conversations": [
                        {"from": "human" if m["role"] == "user" else "gpt", "value": m["content"]}
                        for m in messages
                    ],
                    "source_id": row.get("sample_id") or row.get("pilot_source_id") or row.get("id"),
                    "language": row["language"],
                }
                dst.write(json.dumps(converted, ensure_ascii=False) + "\n")
                count += 1
                languages[row["language"]] += 1
        if count != expected_count:
            temp.unlink()
            raise ValueError(f"{split} count: {count} != {expected_count}")
        temp.replace(output)
        report["source"][split] = expected_sha
        report["converted"][split] = {"rows": count, "sha256": digest(output)}
        report["languages"][split] = dict(sorted(languages.items()))
    info = {
        "afg_sft_train": {"file_name": "train.jsonl", "formatting": "sharegpt"},
        "afg_sft_validation": {"file_name": "validation.jsonl", "formatting": "sharegpt"},
    }
    (target / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (target / "conversion_receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
