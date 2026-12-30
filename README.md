# Edge LLM Bench Suite

Convert, quantise and benchmark small models on one GPU. Speed, quality and tool chaining, scored not eyeballed.

One folder per model, one shared set of scripts. This checkout ships one model, LiquidAI LFM2.5-2.6B, published as safetensors: you convert it to an F16 GGUF with llama.cpp's own converter, quantise it yourself into three files, measure all three, and upload the three files to your Hugging Face account. Nothing is trained and nothing is downloaded prebuilt: the GGUF files in this project are the ones your run produced.

## Layout

```
edge-llm-bench-suite/
  README.md                     this file
  requirements.txt
  scripts/                      every script, shared by every model
    config.py                   the models, their paths, the port and the upload repo
    prompts.py                  the five quality prompts, the tool task, the two tool schemas
    scoring.py                  one function per check, each returning pass plus a reason
    llama_server.py             start, health-check, chat, tool call and stop llama-server
    check_llamacpp.py           step 1, checks the install and stops with what is missing
    download_base_model.py      step 2, base safetensors
    convert_to_f16_gguf.py      step 3, safetensors to one F16 GGUF
    quantise_model.py           step 4, F16 to Q8_0, Q5_K_M and Q4_K_M
    measure_speed.py            step 5, llama-bench sweep and streaming TTFT
    measure_quality.py          step 6, five prompts per quant, scored
    measure_toolchain.py        step 7, the chained tool task, scored
    build_report.py             step 8, the four markdown tables
    upload_to_huggingface.py    step 9, the quant files to Hugging Face
  lfm2.5-2.6b/                  one folder per model, at the repo root
    README.md                   this model's results tables
    results/
      .gitkeep
      README.md                 what a run writes in this folder
  work/                         base safetensors, GGUFs, tool sandbox (git-ignored)
```

Two rules keep it that shape:

- A model's folder holds only its README and its results. No script ever goes in there.
- A second model is one new folder at the repo root plus one dict in `MODELS` in `scripts/config.py`. Nothing else changes.

llama.cpp is not built by this suite. It is installed once by hand, and `scripts/check_llamacpp.py` checks that it is there: the four binaries, the converter, and the Python packages the converter imports. When something is missing that step stops and names it, rather than rebuilding anything.

## What one run does

1. Checks that llama.cpp, its converter and the converter's packages are installed.
2. Downloads the base safetensors (5.39 GB) into `work/lfm2.5-2.6b/base_model`.
3. Converts it to `work/lfm2.5-2.6b/models/LFM2.5-2.6B-F16.gguf` with `convert_hf_to_gguf.py` (about 5.4 GB).
4. Quantises that one F16 file into Q8_0, Q5_K_M and Q4_K_M.
5. Measures speed, quality and tool chaining on those three files.
6. Writes the tables into `lfm2.5-2.6b/results/benchmark_table.md`.
7. Uploads the three quant files to your Hugging Face repo.

Every step skips work that is already on disk, so a dropped session can be resumed by rerunning the step that failed.

## The four axes

### 1. Speed, per quant

- `pp512 t/s` and `tg128 t/s` from `llama-bench`: 512 prompt tokens, 128 generated tokens, 3 repeats.
- `TTFT ms` measured on the client, on a streaming HTTP call to `llama-server`, from sending the request to receiving the first content token.

A note on TTFT, because this is where edge benchmark repos usually go wrong. `llama-bench`'s `pp512` figure is a throughput number: how fast the engine works through a 512-token batch. It is not the time to first token. Reporting it as TTFT hides the wait a user actually feels, because a 512-token prefill and the first token of a 60-token chat prompt are different measurements. Here TTFT is request out, first content token back, with the chat template rendered, the prompt processed, the first token sampled and the localhost hop included. The prompt token count is recorded next to every TTFT, because a TTFT without its prompt length says nothing.

### 2. Quality, per quant

Five prompts, five rules, greedy decoding. Each answer is checked by code, never by eye.

| Prompt | What is asked | Pass rule |
| --- | --- | --- |
| `json_entities` | pull four fields out of a one-line note as JSON | parses as one JSON object, keys exactly `person`, `company`, `amount`, `date`, every value a string. A surrounding code fence is tolerated, prose around it is not. |
| `summary_15_words` | summarise a 105-word passage in exactly 15 words | `len(output.split()) == 15` |
| `email_starters` | late-delivery email | at least 3 sentences, sentence 1 starts with `Unfortunately`, sentence 2 with `However` |
| `logic_puzzle` | change from a 500 rupee note after 3 notebooks at 45 and 5 pens at 12 | the last `ANSWER: <number>` line equals 305 |
| `bullet_rules` | 3 bullets on why teams test software | exactly 3 lines starting with `- `, each at most 12 words, the word `the` never appears |

The prompts and their rules live in `scripts/prompts.py` and `scripts/scoring.py`, so a new prompt is one entry in each.

### 3. Tool chaining, per quant

One task that cannot be done in a single call. The model is offered two tools, `read_file` and `write_file`, both sandboxed to `work/lfm2.5-2.6b/tool_sandbox`.

The task: `rates.json` holds one nightly hotel rate per city. Find the lucknow rate, multiply it by 7 nights, and write the total into `answer.txt` as `TOTAL: <number>`. That forces `read_file` first, then `write_file`.

The check is code, not a look at the reply. All four must hold:

- the first tool call is `read_file`, and its path ends with `rates.json`
- a later call is `write_file`, and its path ends with `answer.txt`
- the text written carries the right total, 8750
- `answer.txt` on disk holds that total

Each run also reads `GET /props` from the server it started, and records whether the loaded template carries a tool template. That matters: llama.cpp runs tool calls through the template's own tool block when it has one, and falls back to a generic handler when it does not. The table says which of the two the file had, so a thin handler is visible instead of looking like a model failure. When that request fails the column says `unknown`, because a guess there would be worse than a gap.

### 4. Offload, per quant

NGL 0, half the layers and every layer on the GPU. Prompt and generation speed at each point, so the cost of a partial offload is visible.

## Results

The tables for each model sit in that model's own README, empty until a run fills them: [`lfm2.5-2.6b/README.md`](lfm2.5-2.6b/README.md). `scripts/build_report.py` prints them and writes the same markdown to the model's `results/benchmark_table.md`, so pasting them in is one copy.

The tables ship empty on purpose. Every number in them comes from your own run.

## Run it

Any GPU machine with llama.cpp already built works. On Colab, use a runtime with a GPU and high RAM: Runtime, Change runtime type, `L4 GPU`, and the high-RAM setting. The conversion needs about 6 GB of free RAM.

```python
!git clone https://github.com/tanyadiwedi78-boop/edge-llm-bench-suite.git
%cd edge-llm-bench-suite
!pip install -q -r requirements.txt
```

Then run the steps in order from the repo root, one command each:

| Step | Command | What it does | Time on an L4 |
| --- | --- | --- | --- |
| 1 | `!python scripts/check_llamacpp.py` | checks the four binaries, the converter, the LFM2 support and the converter's packages; builds nothing | under 1 min |
| 2 | `!python scripts/download_base_model.py` | base safetensors into `work/lfm2.5-2.6b/base_model`, 5.39 GB | 2 to 5 min |
| 3 | `!python scripts/convert_to_f16_gguf.py` | F16 GGUF into `work/lfm2.5-2.6b/models`, about 5.4 GB | 3 to 8 min |
| 4 | `!python scripts/quantise_model.py` | Q8_0, Q5_K_M, Q4_K_M from the one F16 file | 3 to 6 min |
| 5 | `!python scripts/measure_speed.py` | offload sweep and streaming TTFT per quant | 8 to 12 min |
| 6 | `!python scripts/measure_quality.py` | five prompts per quant, scored | 5 to 8 min |
| 7 | `!python scripts/measure_toolchain.py` | the chained tool task per quant, scored from the calls | 4 to 7 min |
| 8 | `!python scripts/build_report.py` | prints the four tables, writes `results/benchmark_table.md` | under 1 min |
| 9 | `!python scripts/upload_to_huggingface.py` | uploads the three quant files to Hugging Face | 3 to 10 min |

Expected total: 30 to 55 minutes on an L4 once llama.cpp is built. The build used to be 12 to 18 minutes of that, and it is no longer part of a run. Disk: about 17 GB at peak (5.4 GB base, 5.4 GB F16, 6.5 GB quants), plus whatever the llama.cpp build takes if you build it on the same disk.

## llama.cpp, once

`scripts/check_llamacpp.py` looks for `llama-bench`, `llama-server`, `llama-cli` and `llama-quantize` in `work/llama.cpp/build/bin`, then in `work/llama.cpp/build/bin/Release`, then in the checkout root, then on `PATH`. When the checkout is somewhere else, name it:

```python
import os
os.environ["LLAMACPP_DIR"] = "/content/llama.cpp"   # or C:\llama.cpp on Windows
```

The converter (`convert_hf_to_gguf.py`) and `conversion/lfm2.py` must exist inside that checkout, and `conversion/lfm2.py` must register `Lfm2ForCausalLM`; step 1 checks all three and says which one failed. The converter's own packages come from `requirements.txt`, and step 1 lists any that are missing with the `pip install` line.

### The upload step needs a token

`scripts/upload_to_huggingface.py` reads a Hugging Face write token from the environment and never stores it:

```python
import os
os.environ["HF_TOKEN"] = "paste your write token here"
```

Then `!python scripts/upload_to_huggingface.py`. If the variable is missing or empty the step stops before uploading anything and says so. The repo name is `hf_repo_id` on the model in `scripts/config.py`, default `LFM2.5-2.6B-GGUF`, and it is created under the token's own account if it does not exist.

## Adding a second model later

Two edits, and nothing else:

1. Make `<folder>/README.md` and `<folder>/results/` at the repo root, with a `.gitkeep` and a copy of `lfm2.5-2.6b/results/README.md`.
2. Add one dict to `MODELS` in `scripts/config.py`:

```python
{
    "name": "LFM2.5-350M",
    "folder": "lfm2.5-350m",
    "base_repo_id": "LiquidAI/LFM2.5-350M",
    "n_layers": 16,
    "f16_file": "LFM2.5-350M-F16.gguf",
    "quants": {"Q8_0": "LFM2.5-350M-Q8_0.gguf", "Q4_K_M": "LFM2.5-350M-Q4_K_M.gguf"},
    "hf_repo_id": "LFM2.5-350M-GGUF",
},
```

Then rerun steps 2 to 9. Every script loops over `MODELS`, and each model's files, logs and results stay in its own folder, so a second model never touches the first one's numbers. `n_layers` must be the real layer count from that model's `config.json`.

## What this measures and what it does not

- One model, three quants, one GPU class. It is not a leaderboard.
- Five quality prompts means a pass rate moves in steps of 20 percent.
- One tool task, so the tool column is pass or fail on a single chain, not a tool-calling score, and whether the loaded template carries a tool template is printed beside it.
- Greedy decoding only (temperature 0, seed 42). The same run repeats, but nothing is measured about how often a model gets it right when sampled.
- A pass rule checks the constraint that was asked for, not whether the answer is good.
- The conversion and quantise steps produce the files this suite measures, but they do not measure conversion time, quantise time or quality loss against the original F16 beyond the five prompts.
- `llama-bench` numbers use its own warmup and shapes. They are throughput, not latency, and they will not equal the streaming decode rate. Both are recorded in `results/speed.json`.
- The offload sweep has three points, no KV cache quantisation, no flash-attention toggle, no batching, no concurrency, and peak VRAM is not recorded.
- No thermal or shared-tenant control. Colab GPUs are shared, so the same run an hour later can differ by about 10 percent.
- Not measured: long-context behaviour, energy, peak memory, multi-turn chat, multi-tool planning.

## Reproducibility notes

- llama.cpp is installed by hand and pinned by you, not by this suite. The LFM2 conversion needs a checkout whose `conversion/lfm2.py` registers `Lfm2ForCausalLM`; step 1 checks that file before anything is converted and stops with a clear message when a checkout loses it.
- The converter runs on the CPU and does not need the GPU. `requirements.txt` pins `transformers` to the version llama.cpp's own conversion requirements name (4.57.6). llama.cpp's requirements also pin a CPU build of torch, which this suite does not install, because Colab already ships a CUDA build.
- Decoding is greedy everywhere: `temperature: 0`, `seed: 42`.
- `llama-bench` runs 3 repeats and reports the mean.
- The tool sandbox is reset before every quant, so one run cannot see another's answer file.
