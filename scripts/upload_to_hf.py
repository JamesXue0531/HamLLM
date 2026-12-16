#!/usr/bin/env python3
"""One-click Hugging Face uploader for HamLLM v6.1 Open (Qwen/Qwen4-35B-A3B).

Uploads:
  1. Model Repo   : release/hamllm_v61_open/adapter  -> <hf_user>/HamLLM-v6.1-Qwen4-35B-A3B-LoRA
  2. Dataset Repo : release/hamllm_v61_open/datasets -> <hf_user>/HamLLM-v6.1-Open-Dataset

If not yet logged in, automatically prompts for your Hugging Face Write Token
via official `huggingface_hub.login()` (stored securely in your local HF cache).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Mirror endpoints (e.g. hf-mirror.com) are download-only and reject uploads.
if "hf-mirror.com" in os.environ.get("HF_ENDPOINT", ""):
    print("[info] Clearing download-only HF_ENDPOINT=hf-mirror.com for official Hub upload...")
    os.environ.pop("HF_ENDPOINT", None)

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

from huggingface_hub import HfApi, login  # noqa: E402
from huggingface_hub.errors import LocalTokenNotFoundError  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RELEASE_DIR = ROOT / "release" / "hamllm_v61_open"
DEFAULT_MODEL_NAME = "HamLLM-v6.1-Qwen4-35B-A3B-LoRA"
DEFAULT_DATASET_NAME = "HamLLM-v6.1-Open-Dataset"


def ensure_authenticated(api: HfApi) -> str:
    """Return authenticated Hugging Face username, running interactive login if needed."""
    try:
        info = api.whoami()
        user = info.get("name")
        if user:
            print(f"[auth] Authenticated as Hugging Face user: {user}")
            return user
    except LocalTokenNotFoundError:
        pass
    except Exception as exc:
        print(f"[auth] Not logged in yet ({exc}).")

    print("\n=== Hugging Face Login Required ===")
    print("1. Open: https://huggingface.co/settings/tokens")
    print("2. Create/copy a token with 'Write' permission.")
    print("3. Paste it below (characters stay hidden while pasting) and press Enter:\n")
    login(add_to_git_credential=False)
    info = api.whoami()
    user = info["name"]
    print(f"[auth] Successfully logged in as: {user}")
    return user


def patch_card_placeholders(card_path: Path, username: str, model_repo: str, dataset_repo: str) -> None:
    """Replace <YOUR_HF_USERNAME> placeholders in Model/Dataset Cards with real repo IDs."""
    if not card_path.is_file():
        return
    txt = card_path.read_text(encoding="utf-8")
    updated = (
        txt.replace("<YOUR_HF_USERNAME>/HamLLM-v6.1-Qwen4-35B-A3B-LoRA", model_repo)
        .replace("<YOUR_HF_USERNAME>/HamLLM-v6.1-Open-Dataset", dataset_repo)
        .replace("<YOUR_HF_USERNAME>", username)
    )
    if updated != txt:
        card_path.write_text(updated, encoding="utf-8")
        print(f"[card] Updated repo links in {card_path.relative_to(ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload HamLLM v6.1 Open adapter & datasets to Hugging Face.")
    parser.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)
    parser.add_argument("--model-repo", default="", help="Override target model repo ID (e.g. user/repo)")
    parser.add_argument("--dataset-repo", default="", help="Override target dataset repo ID (e.g. user/repo)")
    parser.add_argument("--private", action="store_true", help="Create repositories as private (default: public)")
    parser.add_argument("--skip-model", action="store_true", help="Skip uploading the LoRA adapter")
    parser.add_argument("--skip-dataset", action="store_true", help="Skip uploading the dataset")
    args = parser.parse_args()

    adapter_dir = args.release_dir / "adapter"
    datasets_dir = args.release_dir / "datasets"

    if not args.skip_model and not (adapter_dir / "adapter_model.safetensors").is_file():
        print(f"ERROR: Missing adapter weights in {adapter_dir}", file=sys.stderr)
        return 1
    if not args.skip_dataset and not (datasets_dir / "sft_v6_open_8802.jsonl").is_file():
        print(f"ERROR: Missing SFT dataset in {datasets_dir}", file=sys.stderr)
        return 1

    api = HfApi()
    username = ensure_authenticated(api)

    model_repo = args.model_repo.strip() or f"{username}/{DEFAULT_MODEL_NAME}"
    dataset_repo = args.dataset_repo.strip() or f"{username}/{DEFAULT_DATASET_NAME}"

    patch_card_placeholders(adapter_dir / "README.md", username, model_repo, dataset_repo)
    patch_card_placeholders(datasets_dir / "README.md", username, model_repo, dataset_repo)

    if not args.skip_model:
        print(f"\n[1/2] Creating & uploading Model Repo -> https://huggingface.co/{model_repo} (private={args.private})")
        api.create_repo(repo_id=model_repo, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(
            repo_id=model_repo,
            repo_type="model",
            folder_path=str(adapter_dir),
            commit_message="Upload HamLLM v6.1 Open (Qwen/Qwen4-35B-A3B QLoRA + Redline DPO adapter)",
        )
        print(f"[ok] Model uploaded: https://huggingface.co/{model_repo}")

    if not args.skip_dataset:
        print(f"\n[2/2] Creating & uploading Dataset Repo -> https://huggingface.co/datasets/{dataset_repo} (private={args.private})")
        api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=args.private, exist_ok=True)
        api.upload_folder(
            repo_id=dataset_repo,
            repo_type="dataset",
            folder_path=str(datasets_dir),
            commit_message="Upload HamLLM v6.1 Open bilingual SFT (8,802) & Redline DPO (109) datasets",
        )
        print(f"[ok] Dataset uploaded: https://huggingface.co/datasets/{dataset_repo}")

    print("\n=== All Hugging Face uploads completed! ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
