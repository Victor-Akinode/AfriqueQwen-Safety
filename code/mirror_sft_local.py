"""Mirror completed node-local SFT checkpoints to persistent scratch.

The trainer never writes model shards directly to Lustre. A checkpoint is
eligible only after Trainer.on_save marks it complete. Partial remote copies
remain in dot-prefixed staging directories and are never used for resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sync(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-a", "--delete", f"{source}/", f"{target}/"],
        check=True,
        timeout=1800,
    )


def same_files(source: Path, target: Path) -> bool:
    for path in source.rglob("*"):
        if path.is_file():
            other = target / path.relative_to(source)
            if (not other.is_file() or other.stat().st_size != path.stat().st_size
                    or sha256(other) != sha256(path)):
                return False
    return True


def mirror_checkpoint(source: Path, remote: Path) -> None:
    target = remote / source.name
    if (target / ".mirrored").is_file():
        return
    if target.exists():
        raise RuntimeError(f"Unverified checkpoint target already exists: {target}")
    staging = remote / f".{source.name}.partial"
    sync(source, staging)
    if not same_files(source, staging):
        raise RuntimeError(f"Checkpoint copy differs: {source.name}")
    staging.rename(target)
    (target / ".mirrored").write_text("complete\n")


def mirror_final(local: Path, remote: Path) -> None:
    stage = remote / ".final.partial"
    stage.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rsync", "-a", "--delete", "--exclude=/checkpoint-*/", f"{local}/", f"{stage}/"],
        check=True,
        timeout=1800,
    )
    if not (stage / "training_complete.json").is_file():
        raise RuntimeError("Final training receipt missing from mirror")
    weights = sorted(local.glob("*.safetensors"))
    if not weights:
        raise RuntimeError("Final model weights missing locally")
    hashes = {}
    for weight in weights:
        other = stage / weight.name
        if not other.is_file():
            raise RuntimeError(f"Final weight copy differs: {weight.name}")
        local_sha, remote_sha = sha256(weight), sha256(other)
        if local_sha != remote_sha:
            raise RuntimeError(f"Final weight copy differs: {weight.name}")
        hashes[weight.name] = remote_sha
    for path in local.iterdir():
        if path.is_file():
            other = stage / path.name
            if not other.is_file() or other.stat().st_size != path.stat().st_size:
                raise RuntimeError(f"Final file copy differs: {path.name}")
    (stage / "mirror_receipt.json").write_text(json.dumps({
        "passed": True,
        "weight_sha256": hashes,
        "training_receipt": json.loads((stage / "training_complete.json").read_text()),
    }, indent=2) + "\n")
    final = remote / "final"
    if final.exists():
        raise RuntimeError(f"Final model already exists: {final}")
    stage.rename(final)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--remote", type=Path, required=True)
    parser.add_argument("--stop", type=Path, required=True)
    args = parser.parse_args()
    args.remote.mkdir(parents=True, exist_ok=True)
    failures = 0
    while True:
        try:
            for checkpoint in sorted(args.local.glob("checkpoint-*")):
                if (checkpoint / ".ready_to_mirror").is_file():
                    mirror_checkpoint(checkpoint, args.remote)
            if args.stop.exists():
                if (args.local / "training_complete.json").is_file():
                    mirror_final(args.local, args.remote)
                    return
                # A failed trainer may still leave a resumable checkpoint.
                return
            failures = 0
        except (OSError, RuntimeError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            failures += 1
            print(f"Mirror attempt {failures} failed: {exc}", flush=True)
            if args.stop.exists() and failures >= 3:
                raise
        time.sleep(30 if not args.stop.exists() else 10)


if __name__ == "__main__":
    main()
