"""Step 1: check that llama.cpp and its converter are installed, and say what to fix."""

import importlib.util
import subprocess

from config import (
    CONVERSION_PACKAGES,
    CONVERSION_TRANSFORMERS_VERSION,
    CONVERT_SCRIPT_NAME,
    LFM2_CONVERSION_FILE,
    LLAMACPP_BINARY_NAMES,
    LLAMACPP_DIR_ENV,
    find_binary,
    llamacpp_dir,
)


def check_gpu() -> None:
    """Print the GPU that will be used, or say plainly that the sweep runs on the CPU."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        print("no nvidia-smi found: the offload sweep will run on the CPU")
        return
    gpu_line = result.stdout.strip().splitlines()[0]
    print("GPU:", gpu_line)


def check_binaries() -> None:
    """Stop the step when one of the four llama.cpp binaries cannot be found."""
    for name in LLAMACPP_BINARY_NAMES:
        print("found", find_binary(name))
    print("binaries ready:", ", ".join(LLAMACPP_BINARY_NAMES))


def check_converter() -> None:
    """Stop the step when the converter or the LFM2 architecture file is missing."""
    folder = llamacpp_dir()
    convert_script = folder / CONVERT_SCRIPT_NAME
    if not convert_script.exists():
        raise SystemExit(
            f"missing {convert_script}: the converter ships inside the llama.cpp checkout.\n"
            f"Point {LLAMACPP_DIR_ENV} at the checkout that holds {CONVERT_SCRIPT_NAME}."
        )
    architecture_file = folder / LFM2_CONVERSION_FILE
    if not architecture_file.exists():
        raise SystemExit(
            f"missing {architecture_file}: this llama.cpp cannot convert LFM2.\n"
            "Update the checkout to a commit whose conversion/lfm2.py exists."
        )
    with open(architecture_file, "r", errors="replace") as handle:
        text = handle.read()
    if "Lfm2ForCausalLM" not in text:
        raise SystemExit(
            f"{architecture_file} does not register Lfm2ForCausalLM, so LFM2.5 cannot be "
            "converted with this checkout: update llama.cpp."
        )
    print("converter ready:", convert_script)


def check_conversion_packages() -> None:
    """Stop the step when the converter's packages are missing, and name the install."""
    missing = []
    for name in CONVERSION_PACKAGES:
        try:
            found = importlib.util.find_spec(name)
        except ModuleNotFoundError:
            # a dotted name whose parent package is absent is simply missing
            found = None
        if found is None:
            missing.append(name)
    if missing:
        pip_names = []
        for name in missing:
            # pip knows protobuf, not google.protobuf
            pip_names.append(name.split(".")[-1])
        raise SystemExit(
            f"missing python packages: {', '.join(missing)}\n"
            f"install them with:\n  pip install {' '.join(pip_names)}\n"
            f"llama.cpp's own conversion requirements pin transformers=="
            f"{CONVERSION_TRANSFORMERS_VERSION}."
        )
    print("conversion packages ready:", ", ".join(CONVERSION_PACKAGES))


def main() -> None:
    """Run the four checks in order. Nothing is built and nothing is downloaded here."""
    check_gpu()
    check_binaries()
    check_converter()
    check_conversion_packages()
    print("step 1 done: llama.cpp is installed, nothing was built")


if __name__ == "__main__":
    main()
