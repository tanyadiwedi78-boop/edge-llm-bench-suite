"""Every setting the steps share: the models, the paths, the port and the upload repo."""

import os
import shutil
from pathlib import Path
from typing import Any

# The checkout root: this file sits in scripts/, so the root is one level up.
REPO_ROOT = Path(__file__).resolve().parent.parent

# One dict per model. A second model is one more dict here plus one folder at the repo root.
MODELS: list[dict[str, Any]] = [
    {
        "name": "LFM2.5-2.6B",
        "folder": "lfm2.5-2.6b",
        "base_repo_id": "LiquidAI/LFM2.5-2.6B",
        "n_layers": 30,
        "f16_file": "LFM2.5-2.6B-F16.gguf",
        "quants": {
            "Q8_0": "LFM2.5-2.6B-Q8_0.gguf",
            "Q5_K_M": "LFM2.5-2.6B-Q5_K_M.gguf",
            "Q4_K_M": "LFM2.5-2.6B-Q4_K_M.gguf",
        },
        "hf_repo_id": "LFM2.5-2.6B-GGUF",
    },
]

# llama.cpp is installed once by hand and never built by this suite. Point this variable
# at the checkout when it does not sit in work/llama.cpp.
LLAMACPP_DIR_ENV = "LLAMACPP_DIR"
LLAMACPP_BINARY_NAMES = ["llama-bench", "llama-server", "llama-cli", "llama-quantize"]

# The converter and the architecture file that must exist inside that checkout.
CONVERT_SCRIPT_NAME = "convert_hf_to_gguf.py"
LFM2_CONVERSION_FILE = "conversion/lfm2.py"

# The converter imports these. check_llamacpp.py names any that are missing.
CONVERSION_PACKAGES = [
    "numpy",
    "sentencepiece",
    "transformers",
    "gguf",
    "google.protobuf",
    "huggingface_hub",
]
CONVERSION_TRANSFORMERS_VERSION = "4.57.6"

# llama.cpp treats any ngl at or above the layer count as "every layer on the GPU".
FULL_OFFLOAD = 99

WORK_DIR = REPO_ROOT / "work"

# One folder per model sits at the repository root, next to scripts/.
MODEL_FOLDERS_ROOT = REPO_ROOT

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8080
SERVER_START_TIMEOUT_S = 300
SERVER_CONTEXT_TOKENS = 4096

# llama-bench shapes: 512 prompt tokens, 128 generated tokens, 3 repeats.
BENCH_PROMPT_TOKENS = 512
BENCH_GEN_TOKENS = 128
BENCH_REPEATS = 3

# Greedy decoding everywhere, so two runs of the same step match.
SEED = 42

# The first-token measurement streams a real answer, so it needs a real budget.
TTFT_MAX_TOKENS = 128

# The tool test allows a few turns, because a chained task needs one call per turn.
TOOL_MAX_TURNS = 4
TOOL_MAX_TOKENS = 256

# Upload step. The token is read from this environment variable, never stored here.
HF_TOKEN_ENV = "HF_TOKEN"

# Files the download step needs from the base repository, so the 5.4 GB clone stays small.
BASE_FILE_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.jinja",
    "tokenizer*",
]


def llamacpp_dir() -> Path:
    """Return the llama.cpp checkout: LLAMACPP_DIR when it is set, else work/llama.cpp."""
    override = os.environ.get(LLAMACPP_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return WORK_DIR / "llama.cpp"


def binary_candidates(name: str) -> list[Path]:
    """Return every place one llama.cpp binary may sit, in the order they are tried."""
    suffix = ".exe" if os.name == "nt" else ""
    folder = llamacpp_dir()
    return [
        folder / "build" / "bin" / (name + suffix),
        folder / "build" / "bin" / "Release" / (name + suffix),
        folder / (name + suffix),
    ]


def find_binary(name: str) -> Path:
    """Return one llama.cpp binary, or stop and name every place that was checked."""
    for path in binary_candidates(name):
        if path.exists():
            return path
    on_path = shutil.which(name)
    if on_path is not None:
        return Path(on_path)
    checked = "\n  ".join(str(path) for path in binary_candidates(name))
    raise SystemExit(
        f"llama.cpp binary '{name}' not found.\n"
        f"Checked:\n  {checked}\n  and PATH.\n"
        f"Build llama.cpp once by hand, or point {LLAMACPP_DIR_ENV} at the checkout "
        "that holds it."
    )


def model_work_dir(model: dict[str, Any]) -> Path:
    """Return the working folder of one model, which holds everything a run downloads."""
    return WORK_DIR / model["folder"]


def base_model_dir(model: dict[str, Any]) -> Path:
    """Return the folder one model's base safetensors are downloaded into."""
    return model_work_dir(model) / "base_model"


def gguf_dir(model: dict[str, Any]) -> Path:
    """Return the folder one model's F16 file and quant files are written into."""
    return model_work_dir(model) / "models"


def tool_sandbox_dir(model: dict[str, Any]) -> Path:
    """Return the only folder the tool-chaining test may read and write."""
    return model_work_dir(model) / "tool_sandbox"


def results_dir(model: dict[str, Any]) -> Path:
    """Return the model's results folder, in the model's own folder at the repo root."""
    return MODEL_FOLDERS_ROOT / model["folder"] / "results"


def raw_output_dir(model: dict[str, Any]) -> Path:
    """Return the folder that keeps every raw answer and tool transcript."""
    return results_dir(model) / "raw_outputs"


def f16_path(model: dict[str, Any]) -> Path:
    """Return the F16 GGUF path of one model."""
    return gguf_dir(model) / model["f16_file"]


def quant_path(model: dict[str, Any], quant: str) -> Path:
    """Return the file path of one quant of one model."""
    return gguf_dir(model) / model["quants"][quant]


def speed_results_path(model: dict[str, Any]) -> Path:
    """Return the file the speed step writes."""
    return results_dir(model) / "speed.json"


def quality_results_path(model: dict[str, Any]) -> Path:
    """Return the file the quality step writes."""
    return results_dir(model) / "quality.json"


def toolchain_results_path(model: dict[str, Any]) -> Path:
    """Return the file the tool-chaining step writes."""
    return results_dir(model) / "toolchain.json"


def table_results_path(model: dict[str, Any]) -> Path:
    """Return the file the report step writes, ready to paste into the model README."""
    return results_dir(model) / "benchmark_table.md"


def server_log_path(model: dict[str, Any]) -> Path:
    """Return the file the running server writes its output to."""
    return results_dir(model) / "server.log"
