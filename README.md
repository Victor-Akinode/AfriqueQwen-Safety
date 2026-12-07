# AfriqueQwen Safety

Research code for full supervised fine tuning (SFT), direct preference optimization (DPO), and multilingual reward gap optimization (MPO) on the 4B and 9B AfriqueQwen3.5 50-language Instruct-v1 checkpoints.

This repository contains the training and data-preparation code. It does not contain model weights, cluster credentials, raw outputs, or large datasets. The [private AfriqueQwen Safety dataset repository](https://huggingface.co/datasets/Victor-Akinode/AfriqueQwen-Safety-Data) contains the frozen SFT train and validation files, the frozen 4B and 9B DPO/MPO splits, and their manifests. The dataset belongs to Victor's personal Hugging Face account. While private, only the owner can access it. Read the [SFT source review](docs/SFT_SOURCE_REVIEW.md) before reuse.

## Starting checkpoints and experiment design

| Run | Starting checkpoint | Training input |
| --- | --- | --- |
| 4B SFT | `McGill-NLP/AfriqueQwen3.5-4B-50Langs-Instruct-v1` at `0ff0ff64853f73e7065d6f743585309ad87755d3` | Frozen five-language SFT split |
| 9B SFT | `McGill-NLP/AfriqueQwen3.5-9B-50Langs-Instruct-v1` at `693f12e444a30971ca53889128d7bade9491ecb3` | Same frozen SFT split |
| 4B/9B DPO | The matching original Instruct-v1 checkpoint | Checkpoint-specific preference split |
| 4B/9B MPO | The matching original Instruct-v1 checkpoint | Checkpoint-specific preference split with paired English reference |

These are independent branches. DPO and MPO do not start from our new SFT checkpoint. The English source families are the same across branches, while each starting checkpoint generates its own preferred refusal. The target languages are Yoruba, Hausa, Igbo, and Swahili. TranslatePsy translates the new preferred refusals; the frozen input also retains the English pair for MPO.

The SFT split has 83,447 training rows and 4,048 validation rows. Each model-specific preference release has 100 English source families and four translated versions. DPO uses 450 train and 50 validation rows. MPO uses 360 train and 40 validation target-language rows, each with its English counterpart. The split is grouped by source family, so a source family does not cross train and validation.

## Files

- `code/prepare_sft_lf.py`: verifies the SFT source hashes and converts it to LLaMA Factory ShareGPT format.
- `code/train_instruct_sft.py`: full SFT with an assistant-label check, finite-loss check, and preflight receipt.
- `code/mirror_sft_local.py`: copies complete node-local SFT checkpoints to persistent storage with hash checks.
- `code/generate_refusals_wrapped.py`, `code/select_model_refusals.py`, `code/translate_selected_lynx_recovery.py`, and `code/assemble_model_preference.py`: build checkpoint-specific preference data.
- `code/audit_frozen_preference.py`: checks hashes, source-family split, answer labels, and token lengths.
- `code/objectives.py` and `code/train_preference_lynx.py`: DPO and MPO objectives and full training.
- `code/deepspeed_zero2.json`: distributed optimizer configuration for SFT.
- `docs/DATA.md`: data layout, provenance, and current distribution limits.

## Reproduce the runs

1. Create a Python 3.12 environment with a CUDA/PyTorch build compatible with your GPUs. The recorded Lynx preference runtime used PyTorch 2.11.0+cu130, Transformers 5.8.0, and DeepSpeed 0.19.7. The SFT run used LLaMA Factory 0.9.6.dev0. See `requirements-recorded.txt`; this is a recorded environment, not a universal lockfile.
2. Download the two pinned McGill checkpoints and set their local absolute paths in `code/models.json`, using `code/models.example.json` as a template. Do not commit your local paths or tokens.
3. Place the frozen dataset files under `code/data/sft/` and `code/data/preference_frozen_v1/{4b_instruct_v1,9b_instruct_v1}/` as described in `docs/DATA.md`. Verify all SHA-256 values against the dataset manifests.
   Before copying them, run `python code/verify_release.py /path/to/AfriqueQwen-Safety-Data` on the downloaded dataset root. This checks file hashes, row counts, conversation fields, preference labels, language coverage, and source-family splits without loading a model.
4. Run `python code/prepare_sft_lf.py` and inspect `code/sft_lf_data/conversion_receipt.json`. Install the recorded LLaMA Factory 0.9.6.dev0 runtime with a Transformers 5.8 compatible patch. On an eight-GPU Slurm node, set `SFT_PREFLIGHT_LOCAL_ROOT` and `SFT_FULL_LOCAL_ROOT` to directories under `$SLURM_TMPDIR`, then run `torchrun --standalone --nproc_per_node=8 code/train_instruct_sft.py --model 4b_instruct_v1 --preflight`. Repeat for 9B. Inspect each `engineering_pass.json`, then run the same commands without `--preflight` for full SFT. Start `code/mirror_sft_local.py` alongside each full run and point it at the node-local run directory and persistent output directory. Its `--stop` file must be created only after the trainer exits. See the script arguments and your scheduler's node-local storage policy.
5. Run `python code/audit_frozen_preference.py 4b_instruct_v1`, then repeat for `9b_instruct_v1`. Check `frozen_token_audit.json` for `pass: true` before any GPU run.
6. Launch `code/train_preference_lynx.py` with `torchrun` on eight GPUs for each model and method, first in `preflight` mode, then in `train` mode. The trainer checks that the engineering receipt matches the exact data, model config, trainer, and objective hashes. Example: `torchrun --standalone --nproc_per_node=8 code/train_preference_lynx.py 4b_instruct_v1 dpo preflight`. Set `SLURM_TMPDIR` to sufficiently large node-local storage and run under Slurm so `SLURM_JOB_ID` is available. Repeat for the other three model/method combinations and inspect every `engineering_pass.json` before starting full training.

The SFT trainer records a 2e-5 learning rate and one epoch. The preference trainer records a 6e-7 learning rate, two epochs, DPO beta 0.1, and MPO reward-gap scale 1.5. The code is the source of truth for batching, checkpointing, validation, and masking. Inspect the run receipts and metrics before treating a run as complete.

## Scope and attribution

This work adapts the [MPO paper](https://aclanthology.org/2025.acl-long.1149/) to different backbones and target languages. It is not a byte-for-byte reproduction of the authors' training. The original preference source is associated with [PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF), which carries CC BY-NC 4.0 terms. The SFT source includes synthetic model outputs with distribution terms still under review. See `docs/DATA.md` before sharing data beyond the approved collaboration.

The preference translations and model-generated refusals passed structural checks. They have not been certified by native speakers for translation accuracy or by a human safety panel for refusal quality. This distinction matters when interpreting results.

The SFT runtime used a local LLaMA Factory 0.9.6.dev0 build with a Transformers 5.8 compatibility patch that is not included in this repository. The recorded package versions and training commands document the run, but a fresh environment still needs that patch and GPU preflights. This repository also has no code license yet; public visibility alone does not grant reuse rights.
