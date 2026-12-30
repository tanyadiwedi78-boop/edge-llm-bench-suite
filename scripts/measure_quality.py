"""Step 6: run the five quality prompts per quant, score each answer, save the raw text."""

import json
from pathlib import Path
from typing import Any

from config import (
    FULL_OFFLOAD,
    MODELS,
    quality_results_path,
    quant_path,
    raw_output_dir,
    results_dir,
)
from llama_server import chat_completion, start_server, stop_server
from prompts import PROMPTS
from scoring import score_output


def save_raw_output(
    model: dict[str, Any], quant: str, prompt_id: str, output: str
) -> Path:
    """Write one raw answer to disk so the score can always be checked by hand."""
    folder = raw_output_dir(model) / quant
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{prompt_id}.txt"
    with open(path, "w") as handle:
        handle.write(output)
    return path


def run_prompt_set(model: dict[str, Any], quant: str) -> dict[str, Any]:
    """Ask every quality prompt once against one quant and score the answers."""
    path = quant_path(model, quant)
    if not path.exists():
        raise SystemExit(f"missing {path.name}: run scripts/quantise_model.py first")
    print(f"scoring {model['name']} {quant}")
    process = start_server(model, path, FULL_OFFLOAD)
    prompt_rows = []
    try:
        for prompt in PROMPTS:
            print(f"  {prompt['id']}")
            output = chat_completion(prompt["text"], prompt["max_tokens"])
            save_raw_output(model, quant, prompt["id"], output)
            score = score_output(prompt["scorer"], output, prompt["rule"])
            verdict = "PASS" if score.passed else "FAIL"
            print(f"    {verdict}: {score.detail}")
            prompt_rows.append(
                {
                    "prompt_id": prompt["id"],
                    "passed": score.passed,
                    "detail": score.detail,
                    "answer_chars": len(output),
                }
            )
    finally:
        stop_server(process)
    passed = 0
    for row in prompt_rows:
        if row["passed"]:
            passed += 1
    total = len(prompt_rows)
    pass_rate = round(passed / total, 3) if total > 0 else 0.0
    result = {
        "model": model["name"],
        "quant": quant,
        "passed": passed,
        "total": total,
        "pass_rate": pass_rate,
        "prompts": prompt_rows,
    }
    return result


def save_results(model: dict[str, Any], runs: list[dict[str, Any]]) -> None:
    """Write the results file after every quant, so a dropped session keeps what it measured."""
    payload = {"model": model["name"], "runs": runs}
    with open(quality_results_path(model), "w") as handle:
        json.dump(payload, handle, indent=2)


def run_model(model: dict[str, Any]) -> None:
    """Score every quant of one model and save that model's results/quality.json."""
    results_dir(model).mkdir(parents=True, exist_ok=True)
    runs = []
    for quant in model["quants"]:
        runs.append(run_prompt_set(model, quant))
        save_results(model, runs)
    print("")
    for run in runs:
        print(f"{run['model']} {run['quant']}: {run['passed']}/{run['total']} passed")
    print(f"{model['name']}: step 6 done, {quality_results_path(model)}")


def main() -> None:
    """Score every model and quant in config.py."""
    for model in MODELS:
        run_model(model)


if __name__ == "__main__":
    main()
