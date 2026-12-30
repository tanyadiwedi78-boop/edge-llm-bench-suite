"""Step 9: upload one model's quant files to a Hugging Face repository."""

import os
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from config import HF_TOKEN_ENV, MODELS, quant_path


def read_token() -> str:
    """Return the Hugging Face token from the environment, or stop before any upload."""
    token = os.environ.get(HF_TOKEN_ENV, "").strip()
    if not token:
        raise SystemExit(
            f"no token found: set {HF_TOKEN_ENV} first, then run this step again.\n"
            "in a notebook, in its own cell before this one:\n"
            "    import os\n"
            f'    os.environ["{HF_TOKEN_ENV}"] = "<your write token>"\n'
            "in a shell, before python:\n"
            f"    export {HF_TOKEN_ENV}=<your write token>"
        )
    return token


def check_files(model: dict[str, Any]) -> None:
    """Stop the step when a quant file is missing, before anything is uploaded."""
    missing = []
    for quant in model["quants"]:
        path = quant_path(model, quant)
        if not path.exists():
            missing.append(path.name)
    if missing:
        raise SystemExit(
            f"missing quant files: {missing}: run scripts/quantise_model.py first"
        )


def upload_quants(model: dict[str, Any], token: str) -> list[str]:
    """Create the repository when needed and upload every quant file."""
    api = HfApi(token=token)
    repo_id = model["hf_repo_id"]
    repo_url = api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    print("repository:", repo_url)
    uploaded = []
    for quant in model["quants"]:
        path = quant_path(model, quant)
        print(f"uploading {path.name} ({path.stat().st_size / 1e9:.2f} GB)")
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=path.name,
            repo_id=repo_id,
            repo_type="model",
        )
        uploaded.append(path.name)
    return uploaded


def run_model(model: dict[str, Any], token: str) -> None:
    """Upload one model's quant files, or stop with a clear message when one is missing."""
    check_files(model)
    uploaded = upload_quants(model, token)
    print(f"{model['name']}: step 9 done, uploaded", ", ".join(uploaded), "to", model["hf_repo_id"])
    print("check the files at https://huggingface.co/" + model["hf_repo_id"])


def main() -> None:
    """Upload every model in config.py."""
    token = read_token()
    for model in MODELS:
        run_model(model, token)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
