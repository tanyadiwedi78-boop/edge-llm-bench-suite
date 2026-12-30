"""Start one llama-server, talk to it, and stop it again."""

import json
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import requests

from config import (
    SEED,
    SERVER_CONTEXT_TOKENS,
    SERVER_HOST,
    SERVER_PORT,
    SERVER_START_TIMEOUT_S,
    find_binary,
    results_dir,
    server_log_path,
)

SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"


def check_port_free() -> None:
    """Stop before starting when another process already holds the server port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(2)
        if probe.connect_ex((SERVER_HOST, SERVER_PORT)) == 0:
            raise RuntimeError(
                f"port {SERVER_PORT} on {SERVER_HOST} is already in use, so the server started "
                "here would not be the one measured: stop the process holding that port and "
                "run this step again"
            )


def start_server(model: dict[str, Any], gguf_path: Path, ngl: int) -> subprocess.Popen:
    """Start llama-server on the fixed port and wait until it answers."""
    check_port_free()
    folder = results_dir(model)
    folder.mkdir(parents=True, exist_ok=True)
    log_path = server_log_path(model)
    command = [
        str(find_binary("llama-server")),
        "-m",
        str(gguf_path),
        "-ngl",
        str(ngl),
        "-c",
        str(SERVER_CONTEXT_TOKENS),
        "--jinja",
        "--host",
        SERVER_HOST,
        "--port",
        str(SERVER_PORT),
    ]
    print("$", " ".join(command), flush=True)
    with open(log_path, "w") as log_file:
        process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT)
    wait_until_ready(process, log_path)
    return process


def wait_until_ready(process: subprocess.Popen, log_path: Path) -> None:
    """Poll the health endpoint until the server is ready, or fail with the log path."""
    deadline = time.time() + SERVER_START_TIMEOUT_S
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server stopped early, read {log_path}")
        try:
            response = requests.get(f"{SERVER_URL}/health", timeout=5)
        except requests.RequestException:
            response = None
        if response is not None and response.status_code == 200:
            print("server ready")
            return
        time.sleep(2)
    raise RuntimeError(
        f"llama-server not ready after {SERVER_START_TIMEOUT_S}s, read {log_path}"
    )


def stop_server(process: subprocess.Popen) -> None:
    """Stop the server and give the GPU memory back before the next measurement."""
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
    time.sleep(3)


def chat_completion(prompt_text: str, max_tokens: int) -> str:
    """Send one non-streaming chat request and return the answer text."""
    payload = {
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": 0,
        "seed": SEED,
        "max_tokens": max_tokens,
    }
    response = requests.post(f"{SERVER_URL}/v1/chat/completions", json=payload, timeout=600)
    response.raise_for_status()
    body = response.json()
    choices = body.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "")


def post_stream(prompt_text: str, max_tokens: int, include_usage: bool) -> requests.Response:
    """Send one streaming chat request and hand back the open response."""
    payload = {
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": 0,
        "seed": SEED,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if include_usage:
        payload["stream_options"] = {"include_usage": True}
    return requests.post(
        f"{SERVER_URL}/v1/chat/completions", json=payload, stream=True, timeout=600
    )


def streaming_call(prompt_text: str, max_tokens: int) -> dict[str, Any]:
    """Stream one answer and time the first content token from the client side."""
    started = time.perf_counter()
    response = post_stream(prompt_text, max_tokens, include_usage=True)
    if response.status_code == 400:
        # an older server may reject stream_options, so ask again without it
        response.close()
        response = post_stream(prompt_text, max_tokens, include_usage=False)
    first_token_ms = 0.0
    prompt_tokens = 0
    completion_tokens = 0
    with response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage")
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
            choices = chunk.get("choices") or []
            if first_token_ms == 0.0 and choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    first_token_ms = (time.perf_counter() - started) * 1000.0
    total_ms = (time.perf_counter() - started) * 1000.0
    result = {
        "ttft_ms": round(first_token_ms, 1),
        "total_ms": round(total_ms, 1),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "decode_tps": 0.0,
    }
    if first_token_ms > 0.0 and completion_tokens > 1:
        seconds = (total_ms - first_token_ms) / 1000.0
        result["decode_tps"] = round((completion_tokens - 1) / seconds, 2)
    return result


def post_tool_chat(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]], max_tokens: int
) -> dict[str, Any]:
    """Send one chat turn that offers the tools and return the assistant message."""
    payload = {
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0,
        "seed": SEED,
        "max_tokens": max_tokens,
    }
    response = requests.post(f"{SERVER_URL}/v1/chat/completions", json=payload, timeout=600)
    response.raise_for_status()
    body = response.json()
    choices = body.get("choices") or []
    if not choices:
        return {}
    return choices[0].get("message") or {}


def read_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn the server's tool_calls into plain dicts with parsed arguments."""
    calls = message.get("tool_calls") or []
    parsed_calls = []
    for call in calls:
        function = call.get("function") or {}
        raw_arguments = function.get("arguments")
        arguments: Any = {}
        if isinstance(raw_arguments, dict):
            arguments = raw_arguments
        elif isinstance(raw_arguments, str):
            try:
                arguments = json.loads(raw_arguments)
            except json.JSONDecodeError:
                arguments = {"unparsed": raw_arguments}
        parsed_calls.append(
            {
                "id": str(call.get("id") or ""),
                "name": str(function.get("name") or ""),
                "arguments": arguments,
            }
        )
    return parsed_calls


def tool_template_from_props() -> str:
    """Return whether the loaded template carries a tool template, read from GET /props."""
    try:
        response = requests.get(f"{SERVER_URL}/props", timeout=10)
        response.raise_for_status()
        props = response.json()
    except (requests.RequestException, ValueError):
        return "unknown"
    if props.get("chat_template_tool_use"):
        return "jinja, tool template"
    return "jinja, no tool template"
