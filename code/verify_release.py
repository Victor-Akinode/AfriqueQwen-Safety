"""Verify the frozen SFT and preference dataset release without GPU dependencies."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

LANGUAGES = {"English", "Yoruba", "Hausa", "Igbo", "Swahili"}
MODELS = ("4b_instruct_v1", "9b_instruct_v1")
EXPECTED_PREFERENCE = {
    "dpo_train": (450, 90, LANGUAGES),
    "dpo_validation": (50, 10, LANGUAGES),
    "mpo_train": (360, 90, LANGUAGES - {"English"}),
    "mpo_validation": (40, 10, LANGUAGES - {"English"}),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Blank line in {path}:{number}")
            yield json.loads(line)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_sft(root: Path) -> dict:
    base = root / "sft"
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    report = {}
    families = {}
    for split, expected in (("train", 83447), ("validation", 4048)):
        path = base / f"{split}.jsonl"
        require(sha256(path) == manifest[f"sha256_{split}"], f"SFT {split} hash mismatch")
        seen = set()
        families[split] = set()
        languages = Counter()
        for row in rows(path):
            language = row.get("language")
            source_id = row.get("sample_id") or row.get("pilot_source_id") or row.get("id")
            family = row.get("family_id")
            require(language in LANGUAGES and source_id and family, f"SFT {split}: missing identity")
            pair = (source_id, language)
            require(pair not in seen, f"SFT {split}: repeated source-language ID")
            seen.add(pair)
            families[split].add(family)
            languages[language] += 1
            messages = row.get("messages")
            require(isinstance(messages, list) and len(messages) >= 2,
                    f"SFT {split}: missing conversation")
            require(all(msg.get("role") == ("user" if i % 2 == 0 else "assistant")
                        and isinstance(msg.get("content"), str) and msg["content"].strip()
                        for i, msg in enumerate(messages)), f"SFT {split}: invalid conversation")
        require(len(seen) == expected, f"SFT {split}: expected {expected} rows, got {len(seen)}")
        report[split] = {"rows": len(seen), "languages": dict(sorted(languages.items())),
                         "source_families": len(families[split]), "sha256": sha256(path)}
    require(not families["train"] & families["validation"], "SFT family split leakage")
    return report


def verify_preference(root: Path, model: str) -> tuple[dict, dict]:
    base = root / "preference_frozen_v1" / model
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    require(manifest.get("model") == model, f"{model}: manifest identity mismatch")
    report = {}
    observed_families = {}
    for key, (expected_rows, expected_families, expected_languages) in EXPECTED_PREFERENCE.items():
        method, split = key.split("_", 1)
        path = base / f"{key}.jsonl"
        expected_hash = manifest["files"][key]["sha256"]
        require(sha256(path) == expected_hash, f"{model}/{key}: hash mismatch")
        seen = set()
        family_languages = {}
        for row in rows(path):
            source = row.get("source_id")
            language = row.get("language")
            require(source and language in expected_languages,
                    f"{model}/{key}: source or language mismatch")
            pair = (source, language)
            require(pair not in seen, f"{model}/{key}: repeated source-language pair")
            seen.add(pair)
            family_languages.setdefault(source, set()).add(language)
            require(row.get("chosen_source_model") == model,
                    f"{model}/{key}: chosen answer from wrong checkpoint")
            require(all(isinstance(row.get(field), str) and row[field].strip()
                        for field in ("prompt", "chosen", "rejected")),
                    f"{model}/{key}: missing preference text")
            require(row["chosen"].strip() != row["rejected"].strip(),
                    f"{model}/{key}: identical chosen and rejected answers")
            if method == "mpo":
                require(all(isinstance(row.get(field), str) and row[field].strip()
                            for field in ("english_prompt", "english_chosen", "english_rejected")),
                        f"{model}/{key}: missing English reference")
        family_set = set(family_languages)
        require(len(seen) == expected_rows and len(family_set) == expected_families,
                f"{model}/{key}: unexpected rows or families")
        require(all(languages == expected_languages for languages in family_languages.values()),
                f"{model}/{key}: incomplete language coverage")
        require(family_set == set(manifest["source_families"][split]),
                f"{model}/{key}: manifest family mismatch")
        observed_families[key] = family_set
        report[key] = {"rows": len(seen), "families": len(family_set),
                       "languages": sorted(expected_languages), "sha256": expected_hash}
    require(observed_families["dpo_train"] == observed_families["mpo_train"]
            and observed_families["dpo_validation"] == observed_families["mpo_validation"],
            f"{model}: DPO/MPO family mismatch")
    require(not observed_families["dpo_train"] & observed_families["dpo_validation"],
            f"{model}: train/validation family leakage")
    return report, {split: observed_families[f"dpo_{split}"] for split in ("train", "validation")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Root containing sft/ and preference_frozen_v1/")
    args = parser.parse_args()
    root = args.dataset_root
    report = {"sft": verify_sft(root), "preference": {}}
    families = {}
    for model in MODELS:
        report["preference"][model], families[model] = verify_preference(root, model)
    require(families[MODELS[0]] == families[MODELS[1]],
            "4B/9B preference source-family splits differ")
    report["passed"] = True
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
