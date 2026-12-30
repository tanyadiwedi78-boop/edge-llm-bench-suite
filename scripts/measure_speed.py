"""Step 5: speed per quant, the NGL sweep, and a real client-side time to first token."""

import json
import subprocess
from pathlib import Path
from typing import Any

from config import (
    BENCH_GEN_TOKENS,
    BENCH_PROMPT_TOKENS,
    BENCH_REPEATS,
    FULL_OFFLOAD,
    MODELS,
    TTFT_MAX_TOKENS,
    find_binary,
    quant_path,
    results_dir,
    speed_results_path,
)
from llama_server import start_server, stop_server, streaming_call
from prompts import PROMPTS


def offload_points(model: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the three NGL points: CPU only, half the layers, every layer."""
    half_layers = model["n_layers"] // 2
    points = [
        {"label": "cpu_only", "ngl": 0},
        {"label": "half_layers", "ngl": half_layers},
        {"label": "full_offload", "ngl": FULL_OFFLOAD},
    ]
    return points


def read_bench_rows(payload: Any) -> list[dict[str, Any]]:
    """Return the result rows, whether llama-bench printed a list or a wrapper object."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        return payload["results"]
    raise RuntimeError("unexpected llama-bench JSON shape")


def test_name(row: dict[str, Any]) -> str:
    """Return pp or tg for one row, from its test name or from its token counts."""
    if "test" in row:
        return str(row["test"])
    prompt_tokens = int(row.get("n_prompt", 0))
    generated_tokens = int(row.get("n_gen", 0))
    if prompt_tokens > 0 and generated_tokens == 0:
        return "pp"
    if generated_tokens > 0 and prompt_tokens == 0:
        return "tg"
    return ""


def read_throughput(row: dict[str, Any]) -> float:
    """Read tokens per second, which llama.cpp has named two ways across releases."""
    if "avg_ts" in row:
        return float(row["avg_ts"])
    if "tps" in row:
        return float(row["tps"])
    raise KeyError("no tokens per second field in this llama-bench row")


def run_llama_bench(path: Path, ngl: int) -> dict[str, float]:
    """Run llama-bench once and return prompt and generation tokens per second."""
    command = [
        str(find_binary("llama-bench")),
        "-m",
        str(path),
        "-p",
        str(BENCH_PROMPT_TOKENS),
        "-n",
        str(BENCH_GEN_TOKENS),
        "-r",
        str(BENCH_REPEATS),
        "-ngl",
        str(ngl),
        "-o",
        "json",
    ]
    print("$", " ".join(command), flush=True)
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    rows = read_bench_rows(json.loads(result.stdout))
    speeds = {"pp_tps": 0.0, "tg_tps": 0.0}
    for row in rows:
        name = test_name(row)
        if name.startswith("pp"):
            speeds["pp_tps"] = read_throughput(row)
        if name.startswith("tg"):
            speeds["tg_tps"] = read_throughput(row)
    if speeds["pp_tps"] == 0.0 or speeds["tg_tps"] == 0.0:
        raise RuntimeError("llama-bench output held no pp row or no tg row")
    return speeds


def measure_offload(model: dict[str, Any], quant: str) -> list[dict[str, Any]]:
    """Measure prompt and generation speed at each NGL point for one quant."""
    path = quant_path(model, quant)
    rows = []
    for point in offload_points(model):
        print(f"  ngl {point['ngl']} ({point['label']})")
        speeds = run_llama_bench(path, point["ngl"])
        rows.append(
            {
                "label": point["label"],
                "ngl": point["ngl"],
                "pp_tps": round(speeds["pp_tps"], 2),
                "tg_tps": round(speeds["tg_tps"], 2),
            }
        )
        print(f"    pp {speeds['pp_tps']:.2f} t/s, tg {speeds['tg_tps']:.2f} t/s")
    return rows


def mean_of(values: list[float], digits: int) -> float:
    """Return the mean of a list of numbers, or zero when the list is empty."""
    if not values:
        return 0.0
    total = 0.0
    for value in values:
        total += value
    return round(total / len(values), digits)


def measure_ttft(model: dict[str, Any], quant: str) -> dict[str, Any]:
    """Stream one answer per quality prompt and record when the first token landed."""
    path = quant_path(model, quant)
    process = start_server(model, path, FULL_OFFLOAD)
    prompt_rows = []
    try:
        for prompt in PROMPTS:
            print(f"  ttft on {prompt['id']}")
            measurement = streaming_call(prompt["text"], TTFT_MAX_TOKENS)
            prompt_rows.append(
                {
                    "prompt_id": prompt["id"],
                    "ttft_ms": measurement["ttft_ms"],
                    "total_ms": measurement["total_ms"],
                    "prompt_tokens": measurement["prompt_tokens"],
                    "completion_tokens": measurement["completion_tokens"],
                    "decode_tps": measurement["decode_tps"],
                }
            )
            print(f"    first token at {measurement['ttft_ms']} ms")
    finally:
        stop_server(process)
    ttft_values = []
    token_counts = []
    decode_values = []
    for row in prompt_rows:
        if row["ttft_ms"] > 0.0:
            ttft_values.append(row["ttft_ms"])
        if row["prompt_tokens"] > 0:
            token_counts.append(row["prompt_tokens"])
        if row["decode_tps"] > 0.0:
            decode_values.append(row["decode_tps"])
    if not ttft_values:
        raise RuntimeError(
            f"no first token was ever timed, read {results_dir(model) / 'server.log'}"
        )
    summary = {
        "mean_ms": mean_of(ttft_values, 1),
        "mean_prompt_tokens": mean_of(token_counts, 0),
        "mean_decode_tps": mean_of(decode_values, 2),
        "prompts": prompt_rows,
    }
    return summary


def file_size_gb(path: Path) -> float:
    """Return the file size in gigabytes, rounded for the table."""
    return round(path.stat().st_size / 1e9, 2)


def run_one_quant(model: dict[str, Any], quant: str) -> dict[str, Any]:
    """Measure the offload sweep and the first-token time for one quant."""
    path = quant_path(model, quant)
    if not path.exists():
        raise SystemExit(f"missing {path.name}: run scripts/quantise_model.py first")
    print(f"measuring {model['name']} {quant}")
    offload_rows = measure_offload(model, quant)
    ttft_summary = measure_ttft(model, quant)
    result = {
        "model": model["name"],
        "quant": quant,
        "file_size_gb": file_size_gb(path),
        "n_layers": model["n_layers"],
        "offload": offload_rows,
        "ttft": ttft_summary,
    }
    return result


def print_run(run: dict[str, Any]) -> None:
    """Print one quant's numbers as they came out, before anything is written."""
    print(f"\n{run['model']} {run['quant']} ({run['file_size_gb']} GB)")
    for row in run["offload"]:
        print(f"  ngl {row['ngl']:>3}  pp {row['pp_tps']:>8.2f}  tg {row['tg_tps']:>8.2f}")
    print(f"  ttft mean {run['ttft']['mean_ms']} ms")


def save_results(model: dict[str, Any], runs: list[dict[str, Any]]) -> None:
    """Write the results file after every quant, so a dropped session keeps what it measured."""
    payload = {
        "model": model["name"],
        "bench": {
            "prompt_tokens": BENCH_PROMPT_TOKENS,
            "gen_tokens": BENCH_GEN_TOKENS,
            "repeats": BENCH_REPEATS,
        },
        "runs": runs,
    }
    with open(speed_results_path(model), "w") as handle:
        json.dump(payload, handle, indent=2)


def run_model(model: dict[str, Any]) -> None:
    """Measure every quant of one model and save that model's results/speed.json."""
    results_dir(model).mkdir(parents=True, exist_ok=True)
    runs = []
    for quant in model["quants"]:
        run = run_one_quant(model, quant)
        print_run(run)
        runs.append(run)
        save_results(model, runs)
    print(f"\n{model['name']}: step 5 done, {speed_results_path(model)}")


def main() -> None:
    """Measure every model and quant in config.py."""
    for model in MODELS:
        run_model(model)


if __name__ == "__main__":
    main()
