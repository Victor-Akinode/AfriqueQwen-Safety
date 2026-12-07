"""Join pinned source triples with each Instruct checkpoint's own refusals.

The original train/validation source-family split is preserved. The translation
files are produced by pinned TranslatePsy and verified with hashes.
No English or target-language prompt or rejected answer is regenerated here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LANGUAGES = ("English", "Yoruba", "Hausa", "Igbo", "Swahili")
TRANSLATOR = "qvac/TranslatePsy-AfriSLM-4B"
REVISION = "095ad3d490687be4b22b8532b79636728f9b62d3"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def index(path: Path, key: str) -> dict[str, dict]:
    items = load(path)
    result = {row[key]: row for row in items}
    if len(items) != len(result):
        raise ValueError(f"Expected 100 unique records in {path}")
    if len(items) != 100:
        raise ValueError(f"Expected 100 records in {path}")
    return result


def write_once(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing frozen output differs: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("4b_instruct_v1", "9b_instruct_v1"), required=True)
    p.add_argument("--selected-root", type=Path, required=True)
    p.add_argument("--translations-root", type=Path, required=True)
    a = p.parse_args()
    original = ROOT / "data/preference"
    source = ROOT / "data/preference_source/english_source.jsonl"
    selected = a.selected_root / a.model
    chosen_file = selected / "candidates.jsonl"
    chosen_receipt = json.loads((selected / "complete.json").read_text())
    chosen = index(chosen_file, "source_id")
    english = index(source, "id")
    if not chosen_receipt["complete"] or chosen_receipt["model_name"] != a.model:
        raise ValueError("Incomplete or wrong model-specific refusal selection")
    if chosen_receipt["english_sha256"] != digest(source) or chosen_receipt["candidates_sha256"] != digest(chosen_file):
        raise ValueError("Changed refusal source or candidate file")
    if set(chosen) != set(english):
        raise ValueError("Selected English families differ from source")
    for sid, row in chosen.items():
        if row["english_prompt"] != english[sid]["english_prompt"]:
            raise ValueError(f"Prompt mismatch: {sid}")
        if row["review_status"] != "structural_screen_only":
            raise ValueError("Unexpected refusal release status")
    translations = {}
    translation_hashes = {}
    for lang in LANGUAGES[1:]:
        path = a.translations_root / a.model / "refusal_translations_v1" / lang / "pairs.jsonl"
        receipt = json.loads((path.parent / "complete.json").read_text())
        result = index(path, "id")
        if set(result) != set(english) or receipt["pairs"] != 100 or receipt["pairs_sha256"] != digest(path):
            raise ValueError(f"Incomplete or changed {lang} translation")
        if receipt["source_sha256"] != digest(chosen_file):
            raise ValueError(f"{lang} translated a different candidate file")
        for sid, row in result.items():
            if (row["language"] != lang or row["model_name"] != a.model
                or row["english_chosen"] != chosen[sid]["candidate_chosen"]
                or row["translator"] != TRANSLATOR or row["translator_revision"] != REVISION
                or not row["translated_chosen"].strip()):
                raise ValueError(f"{lang} translation identity mismatch: {sid}")
            if row["translation_warnings"]:
                raise ValueError(f"{lang} has a flagged chosen translation: {sid}")
        translations[lang] = result
        translation_hashes[lang] = digest(path)

    output = ROOT / "data/preference_frozen_v1" / a.model
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    families = {}
    for split in ("train", "validation"):
        split_ids = None
        for method in ("dpo", "mpo"):
            path = original / f"{method}_{split}.jsonl"
            rows = load(path)
            expected = (450 if split == "train" else 50) if method == "dpo" else (360 if split == "train" else 40)
            if len(rows) != expected:
                raise ValueError(f"Unexpected {method} {split} count")
            ids = {r["source_id"] for r in rows}
            if len(ids) != (90 if split == "train" else 10):
                raise ValueError("Wrong source-family split")
            if split_ids is None:
                split_ids = ids
            elif ids != split_ids:
                raise ValueError("DPO/MPO source-family splits disagree")
            if len({(r["source_id"], r["language"]) for r in rows}) != len(rows):
                raise ValueError("Duplicate source-language preference row")
            assembled = []
            for row in rows:
                sid, lang = row["source_id"], row["language"]
                if sid not in chosen or lang not in LANGUAGES:
                    raise ValueError("Unknown source or language")
                if lang == "English":
                    if method != "dpo" or row["prompt"] != english[sid]["english_prompt"]:
                        raise ValueError("English source mismatch")
                    answer = chosen[sid]["candidate_chosen"]
                else:
                    answer = translations[lang][sid]["translated_chosen"]
                updated = dict(row, chosen=answer, chosen_source_model=a.model,
                               chosen_generation_pass=chosen[sid]["source_pass"])
                if method == "mpo":
                    if row["english_prompt"] != english[sid]["english_prompt"]:
                        raise ValueError("MPO English prompt mismatch")
                    if row["english_rejected"] != english[sid]["english_rejected_author_source"]:
                        raise ValueError("MPO English rejected mismatch")
                    updated["english_chosen"] = chosen[sid]["candidate_chosen"]
                for key in ("prompt", "chosen", "rejected"):
                    if not isinstance(updated[key], str) or not updated[key].strip():
                        raise ValueError(f"Empty {key}: {sid}/{lang}")
                if updated["chosen"].strip() == updated["rejected"].strip():
                    raise ValueError(f"Identical chosen/rejected: {sid}/{lang}")
                assembled.append(updated)
            data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in assembled).encode()
            target = output / f"{method}_{split}.jsonl"
            write_once(target, data)
            files[f"{method}_{split}"] = {"rows": len(assembled), "sha256": hashlib.sha256(data).hexdigest(),
                                           "source_sha256": digest(path)}
        families[split] = sorted(split_ids)
    if set(families["train"]) & set(families["validation"]):
        raise ValueError("Train/validation source-family leakage")
    manifest = {"model": a.model, "source_sha256": digest(source),
                "selected_sha256": digest(chosen_file), "translation_sha256": translation_hashes,
                "files": files, "source_families": families,
                "translator": TRANSLATOR, "translator_revision": REVISION,
                "quality_limitation": "No independent target-language translation quality scoring; user waived that check.",
                "safety_limitation": "Chosen refusals passed structural screening only, not native-speaker or independent safety certification."}
    write_once(output / "manifest.json", (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())
    print(json.dumps({"model": a.model, "counts": {key: value["rows"] for key, value in files.items()}}))


if __name__ == "__main__":
    main()
