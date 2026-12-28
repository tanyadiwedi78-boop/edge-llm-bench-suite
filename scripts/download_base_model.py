"""Step 2: download the base safetensors model that the converter reads."""

from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from config import BASE_FILE_PATTERNS, MODELS, base_model_dir

# A base folder without these two files cannot be converted.
REQUIRED_FILES = ["config.json", "model.safetensors.index.json"]


def base_looks_complete(model: dict[str, Any]) -> bool:
    """Return True when the base folder already holds the files the converter needs."""
    folder = base_model_dir(model)
    if not folder.exists():
        return False
    for name in REQUIRED_FILES:
        if not (folder / name).exists():
            return False
    return True


def download_base(model: dict[str, Any]) -> Path:
    """Download the config, tokenizer and safetensors of the base model."""
    folder = base_model_dir(model)
    folder.mkdir(parents=True, exist_ok=True)
    print(f"downloading {model['base_repo_id']} into {folder}")
    snapshot_download(
        repo_id=model["base_repo_id"],
        local_dir=str(folder),
        allow_patterns=BASE_FILE_PATTERNS,
    )
    return folder


def check_download(model: dict[str, Any]) -> None:
    """Stop the step when a file the converter needs is missing after the download."""
    folder = base_model_dir(model)
    for name in REQUIRED_FILES:
        if not (folder / name).exists():
            raise SystemExit(f"missing {name} in {folder}: download did not finish")
    print(f"{model['name']}: base model ready in {folder}")


def run_model(model: dict[str, Any]) -> None:
    """Download one model's base files, or reuse the copy already on disk."""
    if base_looks_complete(model):
        print(f"{model['name']}: base model already present, skipping")
    else:
        download_base(model)
    check_download(model)
    print(f"{model['name']}: step 2 done, safetensors are in {base_model_dir(model)}")


def main() -> None:
    """Download the base model of every model in config.py."""
    for model in MODELS:
        run_model(model)


if __name__ == "__main__":
    main()
