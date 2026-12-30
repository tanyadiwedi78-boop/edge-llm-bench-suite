"""Step 4: quantise one model's F16 GGUF into the quant files every later step reads."""

import subprocess
from pathlib import Path
from typing import Any

from config import MODELS, f16_path, find_binary, gguf_dir, quant_path

# The smallest quant here is about 1.6 GB, so a smaller file is a broken quantise.
MIN_PLAUSIBLE_BYTES = 1024 * 1024 * 1024


def quant_ready(path: Path) -> bool:
    """Return True when a complete looking quant file is already on disk."""
    if not path.exists():
        return False
    return path.stat().st_size > MIN_PLAUSIBLE_BYTES


def quantise_one(model: dict[str, Any], quant: str) -> Path:
    """Run llama-quantize for one quant and return the file it wrote."""
    target = quant_path(model, quant)
    command = [
        str(find_binary("llama-quantize")),
        str(f16_path(model)),
        str(target),
        quant,
    ]
    print("$", " ".join(command), flush=True)
    subprocess.run(command, check=True)
    return target


def run_model(model: dict[str, Any]) -> None:
    """Quantise one model's F16 file into every quant named in config.py."""
    if not f16_path(model).exists():
        raise SystemExit(
            f"missing {f16_path(model)}: run scripts/convert_to_f16_gguf.py first"
        )
    gguf_dir(model).mkdir(parents=True, exist_ok=True)
    for quant in model["quants"]:
        target = quant_path(model, quant)
        if quant_ready(target):
            print(f"{model['name']} {quant}: already present, skipping")
            continue
        quantise_one(model, quant)
        if not target.exists():
            raise SystemExit(f"llama-quantize finished but {target} is missing")
        print(f"  {target.name} ({target.stat().st_size / 1e9:.2f} GB)")
    print(f"{model['name']}: step 4 done, quant files are in {gguf_dir(model)}")


def main() -> None:
    """Quantise every model in config.py."""
    for model in MODELS:
        run_model(model)


if __name__ == "__main__":
    main()
