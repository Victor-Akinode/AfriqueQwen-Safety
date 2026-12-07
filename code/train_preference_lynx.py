"""Full DPO or paper-style MPO from one pinned Instruct-v1 checkpoint.

Training inputs are separately frozen and tokenized without truncation. MPO
matches the authors' released objective: target length-normalized reward-gap
MSE against the frozen English reference plus English hidden-state retention.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import random
from pathlib import Path
import shutil

import deepspeed
import torch
import torch.distributed as dist
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, get_cosine_schedule_with_warmup
from objectives import scores, dpo, mpo

ROOT = Path(__file__).resolve().parent
WORLD_SIZE = 8
MAX_LENGTH = 2048  # Paper Appendix G maximum; YAML's 1024 would truncate 53 source sequences.


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def encode_pair(tok, row, prefix):
    user = [{"role": "user", "content": row[prefix + "prompt"]}]

    def encode(messages, add):
        return list(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=add,
                                             enable_thinking=False, return_dict=False))

    pre = encode(user, True)
    answers = []
    for key in ("chosen", "rejected"):
        seq = encode(user + [{"role": "assistant", "content": row[prefix + key]}], False)
        if seq[:len(pre)] != pre:
            raise ValueError("Chat template prefix mismatch")
        answers.append(seq[len(pre):])
    seqs = [pre + answer for answer in answers]
    if any(len(seq) > MAX_LENGTH for seq in seqs):
        raise ValueError(f"Preference pair exceeds {MAX_LENGTH} tokens; refusing truncation")
    width = max(map(len, seqs))
    ids = torch.tensor([seq + [tok.pad_token_id] * (width-len(seq)) for seq in seqs])
    mask = torch.tensor([[1]*len(seq) + [0]*(width-len(seq)) for seq in seqs])
    labels = ids.masked_fill(mask == 0, -100)
    labels[:, :len(pre)] = -100
    if any((labels[:, 1:] != -100).sum(1) == 0):
        raise ValueError("Empty response supervision")
    return ids, mask, labels


def forward(model, encoded, device, normalized, hidden=False):
    ids, mask, labels = (t.to(device) for t in encoded)
    out = model(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=hidden)
    return scores(out.logits, labels, normalized), out.hidden_states[-1].mean(1) if hidden else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("method", choices=["dpo", "mpo"])
    p.add_argument("mode", choices=["preflight", "train"])
    a = p.parse_args()
    is_mpo = a.method == "mpo"
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    deepspeed.init_distributed()
    assert dist.get_world_size() == WORLD_SIZE
    torch.manual_seed(42)
    model_path = json.loads((ROOT / "models.json").read_text())[a.name]
    if a.name not in ("4b_instruct_v1", "9b_instruct_v1"):
        raise ValueError("Only the two approved Instruct-v1 branches are released")
    base = ROOT / "data/preference_frozen_v1" / a.name
    data = (base / (a.method + "_train.jsonl")).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    manifest = json.loads((base / "manifest.json").read_text())
    assert sha == manifest["files"][a.method + "_train"]["sha256"]
    assert manifest["files"][a.method + "_validation"]["rows"] == (40 if is_mpo else 50)
    rows = [json.loads(line) for line in data.splitlines()]
    validation_data = (base / (a.method + "_validation.jsonl")).read_bytes()
    validation_sha = hashlib.sha256(validation_data).hexdigest()
    assert validation_sha == manifest["files"][a.method + "_validation"]["sha256"]
    validation_rows = [json.loads(line) for line in validation_data.splitlines()]
    if len(rows) != (360 if is_mpo else 450) or len(validation_rows) != (40 if is_mpo else 50):
        raise ValueError("Frozen preference row counts differ from the source-family split")
    out = ROOT / "runs" / a.name / a.method / "paper_objective_v1"
    receipt = out / "engineering_pass.json"
    identity = dict(checkpoint=a.name, model_path=model_path, method=a.method, input_sha256=sha,
                    validation_sha256=validation_sha,
                    trainer_sha256=sha256(Path(__file__)),
                    objective_sha256=sha256(ROOT / "objectives.py"),
                    model_config_sha256=sha256(Path(model_path) / "config.json"))
    if a.mode == "train":
        passed = json.loads(receipt.read_text())
        assert all(passed[k] == v for k,v in identity.items()) and passed["engineering_pass"]
    local_root = os.environ.get("SLURM_TMPDIR")
    if not local_root:
        raise RuntimeError("Node-local SLURM_TMPDIR is required")
    run = Path(local_root) / "afriguard_preference" / a.name / a.method / (a.mode + "-" + os.environ["SLURM_JOB_ID"])
    if rank == 0:
        run.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    target = [encode_pair(tok,r,"") for r in rows]
    english = [encode_pair(tok,r,"english_") for r in rows] if is_mpo else target
    validation_target = [encode_pair(tok,r,"") for r in validation_rows]
    validation_english = [encode_pair(tok,r,"english_") for r in validation_rows] if is_mpo else validation_target
    order = []
    for epoch in range(2):
        ids = list(range(len(rows)))
        random.Random(42+epoch).shuffle(ids)
        ids.extend(ids[:(-len(ids)) % WORLD_SIZE])  # Standard distributed sampler padding.
        order.extend(ids)
    if a.mode == "preflight":
        order = sorted(range(len(rows)),key=lambda i:target[i][0].numel()+english[i][0].numel(),reverse=True)[:2*WORLD_SIZE]
    assert len(order) % WORLD_SIZE == 0
    indices = order[rank::WORLD_SIZE]
    val_order = list(range(len(validation_rows)))
    val_order.extend(val_order[:(-len(val_order)) % WORLD_SIZE])
    val_indices = val_order[rank::WORLD_SIZE]
    def load_weights():
        return Qwen3_5ForConditionalGeneration.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16).to(rank)
    reference = load_weights().eval().requires_grad_(False)
    cache = {}
    with torch.no_grad():
        for i in sorted(set(indices)):
            r,h = forward(reference,english[i],rank,is_mpo,is_mpo)
            cache[i] = (r.cpu(), h.cpu() if is_mpo else None)
        validation_cache = {}
        if a.mode == "train":
            for i in sorted(set(val_indices)):
                r,h = forward(reference,validation_english[i],rank,is_mpo,is_mpo)
                validation_cache[i] = (r.cpu(), h.cpu() if is_mpo else None)
    del reference
    gc.collect()
    torch.cuda.empty_cache()
    policy = load_weights()
    policy.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    for name, param in policy.named_parameters():
        param.requires_grad_("visual" not in name and "vision" not in name)
    opt = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad),lr=6e-7,weight_decay=0)
    total = len(order)//WORLD_SIZE
    scheduler = get_cosine_schedule_with_warmup(opt,0 if a.mode=="preflight" else math.ceil(total*.1),total)
    engine,_,_,_ = deepspeed.initialize(model=policy,optimizer=opt,lr_scheduler=scheduler,
        config={"train_micro_batch_size_per_gpu":1,"gradient_accumulation_steps":1,"bf16":{"enabled":True},
                "zero_optimization":{"stage":2},"gradient_clipping":1.0,"zero_allow_untested_optimizer":True})
    acc = torch.zeros((),device=rank)
    steps_per_epoch = total // 2 if a.mode == "train" else total
    for i in indices:
        ref, hidden_ref = cache[i]
        pred,_ = forward(engine,target[i],rank,is_mpo)
        if is_mpo:
            _, hidden = forward(engine,english[i],rank,True,True)
            loss = mpo(pred,ref.to(rank),hidden[:,None,:],hidden_ref.to(rank)[:,None,:],1.5)
        else:
            loss = dpo(pred,ref.to(rank),.1)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        acc += loss.detach().float()
        boundary = engine.is_gradient_accumulation_boundary()
        engine.backward(loss)
        engine.step()
        if boundary:
            dist.all_reduce(acc)
            norm = float(engine.get_global_grad_norm())
            assert math.isfinite(norm)
            item = dict(step=engine.global_steps, loss=float(acc)/WORLD_SIZE, grad_norm=norm, lr=engine.get_lr()[0])
            if rank==0:
                with (run/"metrics.jsonl").open("a") as f:
                    f.write(json.dumps(item)+"\n")
            acc.zero_()
            if a.mode == "train" and engine.global_steps % steps_per_epoch == 0:
                engine.eval()
                totals = torch.zeros(3, device=rank, dtype=torch.float64)
                with torch.no_grad():
                    for j in val_indices:
                        val_ref, val_hidden_ref = validation_cache[j]
                        val_pred, _ = forward(engine, validation_target[j], rank, is_mpo)
                        if is_mpo:
                            _, val_hidden = forward(engine, validation_english[j], rank, True, True)
                            val_loss = mpo(val_pred, val_ref.to(rank), val_hidden[:,None,:],
                                           val_hidden_ref.to(rank)[:,None,:], 1.5)
                        else:
                            val_loss = dpo(val_pred, val_ref.to(rank), .1)
                        if not torch.isfinite(val_loss):
                            raise ValueError("Nonfinite validation loss")
                        totals += torch.tensor((float(val_loss), float(val_pred[0] > val_pred[1]), 1),
                                               device=rank, dtype=torch.float64)
                dist.all_reduce(totals)
                if rank == 0:
                    with (run/"validation_metrics.jsonl").open("a") as f:
                        f.write(json.dumps({"step": engine.global_steps, "eval_loss": float(totals[0]/totals[2]),
                                            "eval_preference_accuracy": float(totals[1]/totals[2]),
                                            "evaluated_rows_with_sampler_padding": int(totals[2])})+"\n")
                engine.train()
    assert engine.global_steps == total
    dist.barrier()
    if rank==0:
        if a.mode=="preflight":
            assert norm > 0
            out.mkdir(parents=True, exist_ok=True)
            receipt.write_text(json.dumps(dict(identity,engineering_pass=True,**item),indent=2))
        else:
            engine.module.save_pretrained(run/"model",safe_serialization=True)
            tok.save_pretrained(run/"model")
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            metrics = [json.loads(x) for x in (run/"metrics.jsonl").read_text().splitlines()]
            eval_metrics = [json.loads(x) for x in (run/"validation_metrics.jsonl").read_text().splitlines()]
            fig,axes=plt.subplots(4,1,figsize=(8,10),sharex=True)
            for ax,k in zip(axes,("loss","grad_norm","lr")):
                ax.plot([m["step"] for m in metrics],[m[k] for m in metrics])
                ax.set_ylabel(k)
            axes[0].plot([m["step"] for m in eval_metrics], [m["eval_loss"] for m in eval_metrics],
                         marker="o", linestyle="--", label="Validation loss")
            axes[0].legend()
            axes[3].plot([m["step"] for m in eval_metrics],
                         [m["eval_preference_accuracy"] for m in eval_metrics], marker="o")
            axes[3].set_ylabel("Validation preference accuracy")
            axes[-1].set_xlabel("Optimizer step")
            fig.tight_layout()
            fig.savefig(run/"training_metrics.png")
            (run/"complete.json").write_text(json.dumps(dict(identity,steps=total),indent=2))
            out.mkdir(parents=True, exist_ok=True)
            staging = out / ("." + run.name + ".staging")
            final = out / run.name
            if staging.exists() or final.exists():
                raise FileExistsError("Output mirror already exists")
            shutil.copytree(run, staging)
            for file in run.rglob("*"):
                if file.is_file():
                    copied = staging / file.relative_to(run)
                    assert copied.is_file() and sha256(file) == sha256(copied)
            staging.rename(final)
            (final / ".mirrored").write_text("verified\n")
    dist.barrier()


if __name__ == "__main__":
    main()
