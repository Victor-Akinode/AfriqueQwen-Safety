"""Independent full SFT for pinned AfriqueQwen3.5 Instruct-v1 checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

from transformers import TrainerCallback
from transformers.trainer_utils import get_last_checkpoint

os.environ["DISABLE_VERSION_CHECK"] = "1"  # Local LLaMA Factory supports Transformers 5.8.
from llamafactory.train.tuner import run_exp  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODELS = ("4b_instruct_v1", "9b_instruct_v1")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class Verify(TrainerCallback):
    def __init__(self, out: Path, preflight: bool, expected_train_sha: str, model_sha: str):
        self.out, self.preflight = out, preflight
        self.expected_train_sha, self.model_sha = expected_train_sha, model_sha

    def on_train_begin(self, args, state, control, model=None, train_dataloader=None, **kwargs):
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if trainable < 3_000_000_000 or any("lora_" in n for n, p in model.named_parameters() if p.requires_grad):
            raise RuntimeError(f"Expected full language-model training; trainable={trainable}")
        batch = next(iter(train_dataloader))
        ids, labels = batch["input_ids"], batch["labels"]
        active = labels.ne(-100)
        if not active.any() or not (~active).any() or not (labels[active] == ids[active]).all():
            raise RuntimeError("Assistant-only label mask failed")
        if state.is_world_process_zero:
            (self.out / "parameter_and_mask_check.json").write_text(json.dumps({
                "trainable_parameters": trainable,
                "batch_tokens": int(ids.numel()),
                "supervised_tokens": int(active.sum()),
                "masked_tokens": int((~active).sum()),
            }, indent=2) + "\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key in ("loss", "eval_loss", "grad_norm"):
            if logs and key in logs and not math.isfinite(float(logs[key])):
                raise RuntimeError(f"Nonfinite {key}: {logs[key]}")

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero and not self.preflight:
            checkpoint = self.out / f"checkpoint-{state.global_step}"
            if not checkpoint.is_dir() or not (checkpoint / "trainer_state.json").is_file():
                raise RuntimeError(f"Checkpoint {checkpoint} is incomplete")
            (checkpoint / ".ready_to_mirror").write_text("ready\n")

    def on_train_end(self, args, state, control, **kwargs):
        if state.global_step < 2:
            raise RuntimeError("Fewer than two optimizer steps")
        if state.is_world_process_zero and self.preflight:
            (self.out / "engineering_pass.json").write_text(json.dumps({
                "passed": True, "steps": state.global_step,
                "train_sha256": self.expected_train_sha,
                "model_config_sha256": self.model_sha,
            }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--attempt", default="v2")
    args = parser.parse_args()
    models = json.loads((ROOT / "models.json").read_text())
    model = Path(models[args.model])
    data = ROOT / "sft_lf_data"
    receipt = json.loads((data / "conversion_receipt.json").read_text())
    if receipt["converted"]["train"]["rows"] != 83447 or receipt["converted"]["validation"]["rows"] != 4048:
        raise RuntimeError("Wrong frozen row counts")
    for split in ("train", "validation"):
        if sha(data / f"{split}.jsonl") != receipt["converted"][split]["sha256"]:
            raise RuntimeError(f"Converted {split} hash changed")
    model_sha = sha(model / "config.json")
    preflight_name = f"sft_preflight_{args.attempt}"
    remote_out = ROOT / "runs" / args.model / (preflight_name if args.preflight else "sft_local_v1")
    if args.preflight:
        local_root = os.environ.get("SFT_PREFLIGHT_LOCAL_ROOT")
        if not local_root:
            raise RuntimeError("Preflight requires node-local output storage")
        out = Path(local_root) / args.model / preflight_name
    else:
        local_root = os.environ.get("SFT_FULL_LOCAL_ROOT")
        if not local_root:
            raise RuntimeError("Full SFT requires node-local output storage")
        out = Path(local_root) / args.model / "sft_local_v1"
    if not args.preflight:
        passed = json.loads((ROOT / "runs" / args.model / preflight_name / "engineering_pass.json").read_text())
        if not passed["passed"] or passed["train_sha256"] != receipt["converted"]["train"]["sha256"] or passed["model_config_sha256"] != model_sha:
            raise RuntimeError("Preflight provenance differs")
    out.mkdir(parents=True, exist_ok=True)
    config = dict(
        model_name_or_path=str(model), trust_remote_code=True, template="qwen3_5",
        enable_thinking=False, stage="sft", do_train=True, finetuning_type="full",
        freeze_vision_tower=True, freeze_multi_modal_projector=True,
        freeze_language_model=False, train_on_prompt=False, flash_attn="sdpa",
        gradient_checkpointing=True, packing=False, cutoff_len=8192,
        dataset="afg_sft_train", eval_dataset="afg_sft_validation", dataset_dir=str(data),
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if args.preflight else 16,
        learning_rate=2e-5, num_train_epochs=1.0, lr_scheduler_type="cosine",
        warmup_ratio=0.03, bf16=True, weight_decay=0.0, max_grad_norm=1.0,
        seed=43, data_seed=43, logging_steps=1 if args.preflight else 10,
        save_strategy="no" if args.preflight else "steps",
        save_steps=100, save_total_limit=3,
        output_dir=str(out), overwrite_output_dir=False, report_to="none",
        eval_strategy="no" if args.preflight else "steps", eval_steps=100,
        deepspeed=str(ROOT / "deepspeed_zero2.json"), ddp_timeout=1800,
    )
    if args.preflight:
        config["max_steps"] = 2
    signature_config = dict(config)
    signature_config["output_dir"] = "<NODE_LOCAL_OUTPUT>"
    signature = hashlib.sha256(json.dumps({"config": signature_config, "receipt": receipt, "model_sha": model_sha}, sort_keys=True).encode()).hexdigest()
    signature_path = out / "run_signature.txt"
    if signature_path.exists() and signature_path.read_text() != signature:
        raise RuntimeError("Existing output has a different run signature")
    if not signature_path.exists():
        temporary_signature = signature_path.with_name(f"run_signature.{os.getpid()}.tmp")
        temporary_signature.write_text(signature)
        temporary_signature.replace(signature_path)
    if not args.preflight and (checkpoint := get_last_checkpoint(str(out))):
        config["resume_from_checkpoint"] = checkpoint
    if int(os.environ.get("RANK", "0")) == 0:
        (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    verifier = Verify(out, args.preflight, receipt["converted"]["train"]["sha256"], model_sha)
    run_exp(config, callbacks=[verifier])
    if args.preflight and int(os.environ.get("RANK", "0")) == 0:
        remote_out.mkdir(parents=True, exist_ok=True)
        for name in ("engineering_pass.json", "parameter_and_mask_check.json", "run_config.json", "run_signature.txt", "trainer_log.jsonl"):
            source = out / name
            if source.is_file():
                shutil.copy2(source, remote_out / name)
    if not args.preflight and int(os.environ.get("RANK", "0")) == 0:
        if not list(out.glob("*.safetensors")):
            raise RuntimeError("Full training returned without final model weights")
        (out / "training_complete.json").write_text(json.dumps({
            "train_sha256": receipt["converted"]["train"]["sha256"],
            "model_config_sha256": model_sha,
            "signature": signature,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
