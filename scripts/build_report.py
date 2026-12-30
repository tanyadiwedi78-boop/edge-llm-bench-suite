"""Step 8: turn one model's three results files into the tables for its README."""

import json
from pathlib import Path
from typing import Any

from config import (
    MODELS,
    quality_results_path,
    speed_results_path,
    table_results_path,
    toolchain_results_path,
)
from prompts import PROMPTS


def load_results(path: Path) -> dict[str, Any]:
    """Read one results file, or stop and name the step that writes it."""
    if not path.exists():
        raise SystemExit(f"missing {path}: run the step that writes it first")
    with open(path, "r") as handle:
        return json.load(handle)


def find_full_offload(run: dict[str, Any]) -> dict[str, Any]:
    """Return the every-layer-on-GPU row of one quant's offload sweep."""
    for row in run["offload"]:
        if row["label"] == "full_offload":
            return row
    raise RuntimeError(f"no full offload row for {run['model']} {run['quant']}")


def speed_table(speed: dict[str, Any]) -> list[str]:
    """Build the speed table: one row per quant, at full offload."""
    lines = [
        "| Model | Quant | Size (GB) | pp512 t/s | tg128 t/s | TTFT ms (mean of 5) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for run in speed["runs"]:
        row = find_full_offload(run)
        lines.append(
            f"| {run['model']} | {run['quant']} | {run['file_size_gb']} | "
            f"{row['pp_tps']} | {row['tg_tps']} | {run['ttft']['mean_ms']} |"
        )
    return lines


def offload_table(speed: dict[str, Any]) -> list[str]:
    """Build the offload sweep table: one row per quant and NGL point."""
    lines = [
        "| Model | Quant | NGL | Layers on GPU | pp512 t/s | tg128 t/s |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for run in speed["runs"]:
        layer_count = run["n_layers"]
        for row in run["offload"]:
            on_gpu = min(row["ngl"], layer_count)
            lines.append(
                f"| {run['model']} | {run['quant']} | {row['ngl']} | "
                f"{on_gpu} of {layer_count} | {row['pp_tps']} | {row['tg_tps']} |"
            )
    return lines


def find_quality_run(
    quality: dict[str, Any], model_name: str, quant: str
) -> dict[str, Any] | None:
    """Return the scoring run for one quant, or None when it was not scored."""
    for run in quality["runs"]:
        if run["model"] == model_name and run["quant"] == quant:
            return run
    return None


def verdict_for_prompt(run: dict[str, Any], prompt_id: str) -> str:
    """Return PASS, FAIL or a dash for one prompt of one run."""
    for row in run["prompts"]:
        if row["prompt_id"] == prompt_id:
            return "PASS" if row["passed"] else "FAIL"
    return "-"


def quality_header() -> list[str]:
    """Build the header row from the prompt list, so a new prompt needs no edit here."""
    parts = ["| Model | Quant "]
    for prompt in PROMPTS:
        parts.append(f"| {prompt['id']} ")
    parts.append("| Pass rate |")
    line = "".join(parts)
    divider = "| --- | --- " + "| --- " * len(PROMPTS) + "| ---: |"
    return [line, divider]


def quality_table(speed: dict[str, Any], quality: dict[str, Any]) -> list[str]:
    """Build the quality table: pass or fail per prompt, then the pass rate."""
    lines = quality_header()
    for run in speed["runs"]:
        scored = find_quality_run(quality, run["model"], run["quant"])
        if scored is None:
            cells = []
            for prompt in PROMPTS:
                cells.append("-")
            lines.append(
                f"| {run['model']} | {run['quant']} | "
                + " | ".join(cells)
                + " | not scored |"
            )
            continue
        cells = []
        for prompt in PROMPTS:
            cells.append(verdict_for_prompt(scored, prompt["id"]))
        rate = f"{scored['passed']}/{scored['total']}"
        lines.append(
            f"| {run['model']} | {run['quant']} | " + " | ".join(cells) + f" | {rate} |"
        )
    return lines


def find_tool_run(
    toolchain: dict[str, Any], model_name: str, quant: str
) -> dict[str, Any] | None:
    """Return the tool-chaining run for one quant, or None when it did not run."""
    for run in toolchain["runs"]:
        if run["model"] == model_name and run["quant"] == quant:
            return run
    return None


def tool_table(speed: dict[str, Any], toolchain: dict[str, Any]) -> list[str]:
    """Build the tool-chaining table: verdict, call order and whether a tool template was there."""
    lines = [
        "| Model | Quant | Tool template | Calls made | Tool chain |",
        "| --- | --- | --- | --- | --- |",
    ]
    for run in speed["runs"]:
        tool_run = find_tool_run(toolchain, run["model"], run["quant"])
        if tool_run is None:
            lines.append(f"| {run['model']} | {run['quant']} | - | - | not run |")
            continue
        names = []
        for call in tool_run["calls"]:
            names.append(str(call["name"]))
        order = " then ".join(names) if names else "no tool call"
        verdict = "PASS" if tool_run["passed"] else "FAIL"
        lines.append(
            f"| {run['model']} | {run['quant']} | {tool_run['tool_template']} | "
            f"{order} | {verdict}: {tool_run['detail']} |"
        )
    return lines


def build_markdown(
    speed: dict[str, Any], quality: dict[str, Any], toolchain: dict[str, Any]
) -> str:
    """Join the four tables into one markdown file with a heading each."""
    parts = ["## Speed (full offload)\n"]
    parts.extend(speed_table(speed))
    parts.append("\n## Offload sweep\n")
    parts.extend(offload_table(speed))
    parts.append("\n## Quality\n")
    parts.extend(quality_table(speed, quality))
    parts.append("\n## Tool chaining\n")
    parts.extend(tool_table(speed, toolchain))
    parts.append("")
    return "\n".join(parts)


def run_model(model: dict[str, Any]) -> None:
    """Print one model's tables and save them to its results/benchmark_table.md."""
    speed = load_results(speed_results_path(model))
    quality = load_results(quality_results_path(model))
    toolchain = load_results(toolchain_results_path(model))
    markdown = build_markdown(speed, quality, toolchain)
    print(markdown)
    with open(table_results_path(model), "w") as handle:
        handle.write(markdown)
    print(f"{model['name']}: step 8 done, {table_results_path(model)}")


def main() -> None:
    """Build the tables for every model in config.py."""
    for model in MODELS:
        run_model(model)


if __name__ == "__main__":
    main()
