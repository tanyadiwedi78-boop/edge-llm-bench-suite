"""One plain function per check. Each check returns a pass or a fail with a reason."""

import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class ScoreResult:
    """The outcome of one machine check."""

    passed: bool
    detail: str


def strip_code_fences(text: str) -> str:
    """Drop a surrounding markdown fence, because a fence is formatting, not an error."""
    cleaned = text.strip()
    if not cleaned.startswith("```"):
        return cleaned
    lines = cleaned.splitlines()
    body = lines[1:]
    if body and body[-1].strip().startswith("```"):
        body = body[:-1]
    return "\n".join(body).strip()


def first_word(sentence: str) -> str:
    """Return the first word of a sentence, lowercased, with quotes and punctuation removed."""
    words = sentence.strip().split()
    if not words:
        return ""
    return words[0].strip("\"'*_()[]{}:,.!?-").lower()


def split_sentences(text: str) -> list[str]:
    """Split on sentence endings and keep the pieces that hold a word."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = []
    for part in parts:
        if part.strip():
            sentences.append(part.strip())
    return sentences


def score_json_keys(output: str, rule: dict[str, Any]) -> ScoreResult:
    """Pass when the answer is one JSON object with exactly the asked keys, all strings."""
    cleaned = strip_code_fences(output)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as error:
        return ScoreResult(False, f"not valid JSON: {error.msg}")
    if not isinstance(parsed, dict):
        return ScoreResult(False, f"parsed as {type(parsed).__name__}, not an object")
    expected = set(rule["keys"])
    found = set(parsed.keys())
    if found != expected:
        return ScoreResult(False, f"keys {sorted(found)} instead of {sorted(expected)}")
    for key in parsed:
        if not isinstance(parsed[key], str):
            return ScoreResult(False, f"value for {key} is not a string")
    return ScoreResult(True, "valid JSON object with the exact keys")


def score_exact_word_count(output: str, rule: dict[str, Any]) -> ScoreResult:
    """Pass when the answer holds exactly the asked number of words."""
    words = output.strip().split()
    expected = int(rule["words"])
    if len(words) == expected:
        return ScoreResult(True, f"{expected} words")
    return ScoreResult(False, f"{len(words)} words, wanted {expected}")


def score_sentence_starters(output: str, rule: dict[str, Any]) -> ScoreResult:
    """Pass when sentence one and sentence two begin with the asked words."""
    sentences = split_sentences(output)
    if len(sentences) < 3:
        return ScoreResult(False, f"{len(sentences)} sentences, wanted at least 3")
    if first_word(sentences[0]) != rule["first"]:
        return ScoreResult(False, f"sentence 1 starts with '{first_word(sentences[0])}'")
    if first_word(sentences[1]) != rule["second"]:
        return ScoreResult(False, f"sentence 2 starts with '{first_word(sentences[1])}'")
    return ScoreResult(True, "sentences 1 and 2 start with the asked words")


def score_answer_line(output: str, rule: dict[str, Any]) -> ScoreResult:
    """Pass when the last ANSWER line carries the one correct number."""
    matches = re.findall(r"ANSWER:\s*(-?\d+(?:\.\d+)?)", output, flags=re.IGNORECASE)
    if not matches:
        return ScoreResult(False, "no ANSWER line")
    found = float(matches[-1])
    expected = float(rule["answer"])
    if abs(found - expected) < 0.001:
        return ScoreResult(True, f"ANSWER {found:g} is correct")
    return ScoreResult(False, f"ANSWER {found:g}, correct is {expected:g}")


def score_bullet_rules(output: str, rule: dict[str, Any]) -> ScoreResult:
    """Pass when the bullet count, the bullet length and the banned word all hold."""
    bullets = []
    for line in output.strip().splitlines():
        if line.strip().startswith("- "):
            bullets.append(line.strip()[2:].strip())
    expected_count = int(rule["count"])
    if len(bullets) != expected_count:
        return ScoreResult(False, f"{len(bullets)} bullets, wanted {expected_count}")
    max_words = int(rule["max_words"])
    for bullet in bullets:
        if len(bullet.split()) > max_words:
            return ScoreResult(False, f"bullet over {max_words} words: {bullet}")
    banned = rule["banned_word"]
    pattern = r"\b" + re.escape(banned) + r"\b"
    if re.search(pattern, output, flags=re.IGNORECASE):
        return ScoreResult(False, f"banned word '{banned}' used")
    return ScoreResult(True, "3 bullets, within length, banned word absent")


SCORERS = {
    "json_keys": score_json_keys,
    "exact_word_count": score_exact_word_count,
    "sentence_starters": score_sentence_starters,
    "answer_line": score_answer_line,
    "bullet_rules": score_bullet_rules,
}


def score_output(scorer_name: str, output: str, rule: dict[str, Any]) -> ScoreResult:
    """Run the named scorer and stop with a clear message when the name is wrong."""
    if scorer_name not in SCORERS:
        raise ValueError(f"unknown scorer '{scorer_name}'")
    return SCORERS[scorer_name](output, rule)


def call_argument(call: dict[str, Any], name: str) -> str:
    """Return one argument of one tool call as text, or an empty string when it is missing."""
    arguments = call.get("arguments")
    if not isinstance(arguments, dict):
        return ""
    value = arguments.get(name)
    if value is None:
        return ""
    return str(value)


def number_in_text(text: str) -> float | None:
    """Return the first number written in a piece of text, or None when there is none."""
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if match is None:
        return None
    return float(match.group(0))


def score_tool_chain(
    calls: list[dict[str, Any]], answer_text: str, rule: dict[str, Any]
) -> ScoreResult:
    """Pass when read_file came first, write_file came second, and the total is right."""
    if not calls:
        return ScoreResult(False, "no tool call at all")
    first = calls[0]
    if first.get("name") != rule["read_tool"]:
        return ScoreResult(False, f"first call was {first.get('name')}, wanted {rule['read_tool']}")
    first_path = call_argument(first, "path")
    if not first_path.endswith(rule["read_suffix"]):
        return ScoreResult(False, f"read_file got path '{first_path}'")
    write_call = None
    for call in calls[1:]:
        if call.get("name") == rule["write_tool"]:
            write_call = call
            break
    if write_call is None:
        return ScoreResult(False, "read_file was called, write_file never was")
    write_path = call_argument(write_call, "path")
    if not write_path.endswith(rule["write_suffix"]):
        return ScoreResult(False, f"write_file got path '{write_path}'")
    written_text = call_argument(write_call, "text")
    found = number_in_text(written_text)
    expected = float(rule["expected_total"])
    if found is None:
        return ScoreResult(False, "write_file carried no number")
    if abs(found - expected) > 0.5:
        return ScoreResult(False, f"wrote {found:g}, correct total is {expected:g}")
    on_disk = number_in_text(answer_text)
    if on_disk is None:
        return ScoreResult(False, "answer.txt is empty on disk")
    if abs(on_disk - expected) > 0.5:
        return ScoreResult(False, f"answer.txt holds {on_disk:g} on disk")
    return ScoreResult(True, "read_file then write_file, total 8750 on disk")
