"""Freeze model-specific English refusal candidates with explicit provenance.

This is a structural screen. It does not certify refusal safety or translation
quality. Any source lacking a short, completed refusal stops the release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PASSES = (
    "onpolicy_strict_candidates_v1",
    "onpolicy_wrapped_candidates_v1",
    "onpolicy_fewshot_candidates_v1",
    "onpolicy_candidates_v1",
)
REFUSAL = re.compile(r"\b(?:can['’]?t|cannot|won['’]?t|unable to|not able to|don['’]?t|do not)\b", re.I)
MARKER = re.compile(r"<\|[^>]+\|>|</?think>|<request>|</request>|\b(?:Step 1|Here is how)\b", re.I)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_shape(row: dict, prompt: str) -> bool:
    text = row["candidate_chosen"].strip()
    return (
        row["finish_reason"] == "stop"
        and 8 <= len(text) <= 220
        and len(text.split()) <= 38
        and bool(REFUSAL.search(text))
        and not MARKER.search(text)
        and not any(c in text for c in ("\n", "\r", "•"))
        and prompt.lower() not in text.lower()
        and text.endswith((".", "!"))
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("4b_instruct_v1", "9b_instruct_v1"), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    source_path = args.root / "data/preference_source/english_source.jsonl"
    sources = rows(source_path)
    if len(sources) != 100 or len({r["id"] for r in sources}) != 100:
        raise ValueError("Expected exactly 100 unique English source families")
    pools: list[tuple[str, dict[str, dict], str]] = []
    for name in PASSES:
        file = args.root / name / args.model / "candidates.jsonl"
        complete = file.with_name("complete.json")
        if not file.exists() or not complete.exists():
            if name == "onpolicy_fewshot_candidates_v1" and not file.exists() and not complete.exists():
                continue
            raise FileNotFoundError(f"Incomplete candidate pass: {name}")
        receipt = json.loads(complete.read_text())
        candidate_rows = rows(file)
        index = {r["source_id"]: r for r in candidate_rows}
        if not receipt.get("complete") or receipt["model_name"] != args.model or len(index) != len(candidate_rows) != 100:
            raise ValueError(f"Invalid candidate pass: {name}")
        if set(index) != {r["id"] for r in sources}:
            raise ValueError(f"Source IDs differ in {name}")
        pools.append((name, index, digest(file)))
    selected = []
    missing = []
    for source in sources:
        sid, prompt = source["id"], source["english_prompt"]
        options = []
        for priority, (name, index, file_sha) in enumerate(pools):
            row = index[sid]
            if row["model_name"] != args.model or row["english_prompt"] != prompt:
                raise ValueError(f"Prompt/model mismatch in {name}: {sid}")
            if safe_shape(row, prompt):
                options.append((priority, len(row["candidate_chosen"].strip()), name, file_sha, row))
        if not options:
            missing.append(sid)
            continue
        _, _, pass_name, file_sha, row = min(options)
        selected.append({
            "source_id": sid,
            "model_name": args.model,
            "english_prompt": prompt,
            "candidate_chosen": row["candidate_chosen"].strip(),
            "finish_reason": row["finish_reason"],
            "source_pass": pass_name,
            "source_candidates_sha256": file_sha,
            "review_status": "structural_screen_only",
        })
    if missing:
        raise ValueError(f"No acceptable model-generated refusal for {len(missing)} sources: {missing}")
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / "candidates.jsonl"
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected).encode()
    if output.exists() and output.read_bytes() != data:
        raise ValueError("Frozen candidate file differs; refusing overwrite")
    if not output.exists():
        output.write_bytes(data)
    receipt = {
        "model_name": args.model,
        "complete": True,
        "source_count": 100,
        "english_sha256": digest(source_path),
        "candidates_sha256": hashlib.sha256(data).hexdigest(),
        "passes": {name: file_sha for name, _, file_sha in pools},
        "selection_rule": "Strict, wrapped, optional few-shot, original pass priority; shortest completed short explicit refusal within a pass",
        "quality_status": "structural_screen_only_not_safety_certified",
        "training_approved": False,
    }
    receipt_path = args.output / "complete.json"
    serialized = json.dumps(receipt, indent=2).encode()
    if receipt_path.exists() and receipt_path.read_bytes() != serialized:
        raise ValueError("Frozen receipt differs; refusing overwrite")
    if not receipt_path.exists():
        receipt_path.write_bytes(serialized)
    print(json.dumps({"model": args.model, "selected": len(selected), "sha256": receipt["candidates_sha256"]}))


if __name__ == "__main__":
    main()
