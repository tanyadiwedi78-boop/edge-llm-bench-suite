# results

A run writes these files here. Nothing else belongs in this folder.

| Path | Written by | Content |
| --- | --- | --- |
| `speed.json` | `scripts/measure_speed.py` | one offload row per NGL point, TTFT and prompt token count per prompt, decode rate |
| `quality.json` | `scripts/measure_quality.py` | pass or fail per prompt with the reason, and the pass rate per quant |
| `toolchain.json` | `scripts/measure_toolchain.py` | the chat format handler, every call with its arguments, the verdict |
| `benchmark_table.md` | `scripts/build_report.py` | the four tables, ready to copy into this model's README |
| `raw_outputs/<quant>/<prompt>.txt` | steps 6 and 7 | every raw answer, so any score can be checked by hand |
| `raw_outputs/<quant>/tool_chain.json` | step 7 | the whole tool conversation, turn by turn |
| `server.log` | `scripts/llama_server.py` | the last `llama-server` log, the first thing to read when a start fails. Git-ignored. |

The `.json` files and the raw answers are the record behind the tables, so they stay in git. `server.log` is regenerated on every start and is ignored.
