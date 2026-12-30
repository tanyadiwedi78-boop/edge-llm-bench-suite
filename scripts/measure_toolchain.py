"""Step 7: the tool-chaining test, two calls in a fixed order, checked by code."""

import json
from pathlib import Path
from typing import Any

from config import (
    FULL_OFFLOAD,
    MODELS,
    TOOL_MAX_TOKENS,
    TOOL_MAX_TURNS,
    quant_path,
    raw_output_dir,
    results_dir,
    tool_sandbox_dir,
    toolchain_results_path,
)
from llama_server import (
    post_tool_chat,
    read_tool_calls,
    start_server,
    stop_server,
    tool_template_from_props,
)
from prompts import RATES_CONTENT, TOOL_CHAIN_TASK, TOOLS
from scoring import score_tool_chain


def prepare_sandbox(model: dict[str, Any]) -> None:
    """Reset the folder the tools work in, so every model starts from the same files."""
    folder = tool_sandbox_dir(model)
    folder.mkdir(parents=True, exist_ok=True)
    rates_path = folder / "rates.json"
    with open(rates_path, "w") as handle:
        handle.write(RATES_CONTENT)
    answer_path = folder / "answer.txt"
    if answer_path.exists():
        answer_path.unlink()


def sandbox_path(model: dict[str, Any], requested: str) -> Path:
    """Keep a requested file name inside the sandbox folder."""
    return tool_sandbox_dir(model) / Path(requested).name


def run_read_file(model: dict[str, Any], arguments: dict[str, Any]) -> str:
    """Read one file for the model and return its text, or an error line."""
    path = sandbox_path(model, str(arguments.get("path") or ""))
    if not path.exists():
        return f"ERROR: {path.name} does not exist"
    with open(path, "r") as handle:
        return handle.read()


def run_write_file(model: dict[str, Any], arguments: dict[str, Any]) -> str:
    """Write the model's text into one file and report what was written."""
    path = sandbox_path(model, str(arguments.get("path") or ""))
    text = str(arguments.get("text") or "")
    with open(path, "w") as handle:
        handle.write(text)
    return f"wrote {len(text)} characters to {path.name}"


def execute_tool(model: dict[str, Any], name: str, arguments: dict[str, Any]) -> str:
    """Run one tool call and return the text the model sees back."""
    if name == "read_file":
        return run_read_file(model, arguments)
    if name == "write_file":
        return run_write_file(model, arguments)
    return f"ERROR: unknown tool {name}"


def read_answer_text(model: dict[str, Any]) -> str:
    """Return what ended up in answer.txt, or an empty string when nothing was written."""
    path = tool_sandbox_dir(model) / "answer.txt"
    if not path.exists():
        return ""
    with open(path, "r") as handle:
        return handle.read()


def save_transcript(
    model: dict[str, Any], quant: str, messages: list[dict[str, Any]]
) -> Path:
    """Save the whole conversation, so a failed tool test can be read turn by turn."""
    folder = raw_output_dir(model) / quant
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "tool_chain.json"
    with open(path, "w") as handle:
        json.dump(messages, handle, indent=2)
    return path


def run_tool_chain(model: dict[str, Any], quant: str) -> dict[str, Any]:
    """Give one model the chained task, run every tool it asks for, then score the calls."""
    path = quant_path(model, quant)
    if not path.exists():
        raise SystemExit(f"missing {path.name}: run scripts/quantise_model.py first")
    print(f"tool chain on {model['name']} {quant}")
    prepare_sandbox(model)
    process = start_server(model, path, FULL_OFFLOAD)
    tool_template = tool_template_from_props()
    messages = [{"role": "user", "content": TOOL_CHAIN_TASK["text"]}]
    calls: list[dict[str, Any]] = []
    try:
        for turn in range(TOOL_MAX_TURNS):
            print(f"  turn {turn + 1}")
            message = post_tool_chat(messages, TOOLS, TOOL_MAX_TOKENS)
            turn_calls = read_tool_calls(message)
            if not turn_calls:
                print("    no tool call, model answered in text")
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": message.get("content") or "",
                    "tool_calls": message.get("tool_calls") or [],
                }
            )
            for call in turn_calls:
                calls.append(call)
                result_text = execute_tool(model, call["name"], call["arguments"])
                print(f"    {call['name']} -> {result_text[:60]}")
                messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": result_text}
                )
    finally:
        stop_server(process)
    answer_text = read_answer_text(model)
    save_transcript(model, quant, messages)
    score = score_tool_chain(calls, answer_text, TOOL_CHAIN_TASK["rule"])
    verdict = "PASS" if score.passed else "FAIL"
    print(f"    {verdict}: {score.detail}")
    call_rows = []
    for call in calls:
        call_rows.append({"name": call["name"], "arguments": call["arguments"]})
    result = {
        "model": model["name"],
        "quant": quant,
        "tool_template": tool_template,
        "passed": score.passed,
        "detail": score.detail,
        "calls": call_rows,
        "answer_text": answer_text.strip(),
    }
    return result


def save_results(model: dict[str, Any], runs: list[dict[str, Any]]) -> None:
    """Write the results file after every quant, so a dropped session keeps what it measured."""
    payload = {"model": model["name"], "task": TOOL_CHAIN_TASK["text"], "runs": runs}
    with open(toolchain_results_path(model), "w") as handle:
        json.dump(payload, handle, indent=2)


def run_model(model: dict[str, Any]) -> None:
    """Run the tool test for every quant of one model, then save results/toolchain.json."""
    results_dir(model).mkdir(parents=True, exist_ok=True)
    runs = []
    for quant in model["quants"]:
        runs.append(run_tool_chain(model, quant))
        save_results(model, runs)
    print("")
    for run in runs:
        print(
            f"{run['model']} {run['quant']}: {run['detail']} "
            f"(tool template {run['tool_template']})"
        )
    print(f"{model['name']}: step 7 done, {toolchain_results_path(model)}")


def main() -> None:
    """Run the tool test for every model and quant in config.py."""
    for model in MODELS:
        run_model(model)


if __name__ == "__main__":
    main()
