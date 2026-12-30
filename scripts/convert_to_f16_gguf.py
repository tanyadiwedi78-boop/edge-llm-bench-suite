"""Step 3: convert one model's safetensors into one F16 GGUF with llama.cpp's converter."""

import subprocess
import sys
from pathlib import Path
from typing import Any

from config import (
    CONVERT_SCRIPT_NAME,
    MODELS,
    base_model_dir,
    f16_path,
    gguf_dir,
    llamacpp_dir,
)

# An F16 copy of a 2.6B model is about 5.4 GB, so anything under 4 GB is a broken file.
MIN_PLAUSIBLE_BYTES = 4 * 1024 * 1024 * 1024


def f16_ready(model: dict[str, Any]) -> bool:
    """Return True when a complete looking F16 file is already on disk."""
    path = f16_path(model)
    if not path.exists():
        return False
    return path.stat().st_size > MIN_PLAUSIBLE_BYTES


def check_inputs(model: dict[str, Any]) -> None:
    """Stop the step when the base model or the converter is missing."""
    if not (base_model_dir(model) / "config.json").exists():
        raise SystemExit(
            f"missing base model in {base_model_dir(model)}: "
            "run scripts/download_base_model.py first"
        )
    convert_script = llamacpp_dir() / CONVERT_SCRIPT_NAME
    if not convert_script.exists():
        raise SystemExit(f"missing {convert_script}: run scripts/check_llamacpp.py first")


def convert_to_f16(model: dict[str, Any]) -> Path:
    """Run the converter once and return the F16 GGUF it wrote."""
    folder = llamacpp_dir()
    command = [
        sys.executable,
        str(folder / CONVERT_SCRIPT_NAME),
        str(base_model_dir(model)),
        "--outfile",
        str(f16_path(model)),
        "--outtype",
        "f16",
    ]
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=folder, check=True)
    return f16_path(model)


def run_model(model: dict[str, Any]) -> None:
    """Convert one model to F16 unless that file is already there."""
    gguf_dir(model).mkdir(parents=True, exist_ok=True)
    check_inputs(model)
    if f16_ready(model):
        print(f"{model['name']}: F16 GGUF already present, skipping")
    else:
        convert_to_f16(model)
    path = f16_path(model)
    if not path.exists():
        raise SystemExit(f"converter finished but {path} is missing")
    size_gb = path.stat().st_size / 1e9
    print(
        f"{model['name']}: step 3 done, {path.name} ({size_gb:.2f} GB) "
        f"from {model['base_repo_id']}"
    )


def main() -> None:
    """Convert every model in config.py."""
    for model in MODELS:
        run_model(model)


if __name__ == "__main__":
    main()
