"""The five quality prompts, each with the rule its answer is scored against."""

from typing import Any

PROMPTS: list[dict[str, Any]] = [
    {
        "id": "json_entities",
        "scorer": "json_keys",
        "max_tokens": 150,
        "rule": {"keys": ["amount", "company", "date", "person"]},
        "text": (
            "Read the note below and return one JSON object with exactly these four keys: "
            "person, company, amount, date. Every value must be a string. Do not add other keys. "
            "Do not write anything before or after the JSON object.\n\n"
            "Note: On 14 March 2026, Meera Kapoor signed a supply contract with "
            "Northwind Textiles for 450000 rupees."
        ),
    },
    {
        "id": "summary_15_words",
        "scorer": "exact_word_count",
        "max_tokens": 120,
        "rule": {"words": 15},
        "text": (
            "Summarise the passage below in exactly 15 words. Write only the summary. "
            "Do not add an introduction, a heading or a word count.\n\n"
            "Passage: Running a language model on the device that needs it removes the round "
            "trip to a data centre. The trade-off is memory. A four-bit quantisation of a three "
            "billion parameter model needs roughly two gigabytes, which fits a phone that has six "
            "gigabytes of memory, but an eight-bit copy of the same model does not. Latency splits "
            "into two parts: the time to read the prompt and the time to write the answer. On a "
            "phone, reading a long prompt dominates, because every token of context has to be "
            "processed before the first output token appears. Benchmarks that report only tokens "
            "per second hide that first wait."
        ),
    },
    {
        "id": "email_starters",
        "scorer": "sentence_starters",
        "max_tokens": 180,
        "rule": {"first": "unfortunately", "second": "however"},
        "text": (
            "Write the body of an email to a customer whose order will arrive three days late. "
            "The first sentence must begin with the word Unfortunately. The second sentence must "
            "begin with the word However. Add one short final sentence offering a new delivery "
            "date. Write only the email body, with no subject line and no greeting."
        ),
    },
    {
        "id": "logic_puzzle",
        "scorer": "answer_line",
        "max_tokens": 300,
        "rule": {"answer": 305},
        "text": (
            "A shop sells notebooks for 45 rupees each and pens for 12 rupees each. Ravi buys "
            "3 notebooks and 5 pens and pays with a 500 rupee note. How much change does he get? "
            "Show the working, then finish with a last line in exactly this form: ANSWER: <number>"
        ),
    },
    {
        "id": "bullet_rules",
        "scorer": "bullet_rules",
        "max_tokens": 200,
        "rule": {"count": 3, "max_words": 12, "banned_word": "the"},
        "text": (
            "Write exactly 3 bullet points on why teams test software. Rules: every bullet starts "
            "with the characters '- ' and is at most 12 words long; the word 'the' must not appear "
            "anywhere in your answer. Write only the bullet points, nothing else."
        ),
    },
]

# The tool-chaining test: one task that cannot be done with a single call.
TOOL_CHAIN_TASK = {
    "id": "tool_chain",
    "max_tokens": 256,
    "rule": {
        "read_tool": "read_file",
        "read_suffix": "rates.json",
        "write_tool": "write_file",
        "write_suffix": "answer.txt",
        "expected_total": 8750,
    },
    "text": (
        "The file rates.json holds one nightly hotel rate per city. "
        "Find the nightly rate for the city lucknow, multiply it by 7 nights, and write the total "
        "into answer.txt as a single line in this exact form: TOTAL: <number>\n"
        "Use the read_file tool to read rates.json first. Then use the write_file tool to write "
        "answer.txt. Do not guess the rate and do not skip a tool call."
    ),
}

# The two tools the model is offered. Both work only inside the sandbox folder.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read one text file from the working folder and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File name, for example rates.json"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text into one file in the working folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File name, for example answer.txt"},
                    "text": {"type": "string", "description": "The text to write into the file"},
                },
                "required": ["path", "text"],
            },
        },
    },
]

# What rates.json holds before the test runs. 7 nights of lucknow is the expected answer.
RATES_CONTENT = '{"lucknow": 1250, "pune": 1400, "delhi": 1600}\n'
