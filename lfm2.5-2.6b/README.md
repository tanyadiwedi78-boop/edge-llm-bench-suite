# LFM2.5-2.6B

LiquidAI LFM2.5-2.6B, 30 layers, published as safetensors. This folder holds this model's results and nothing else: the scripts are shared in `scripts/`, and this model's dict in `scripts/config.py` is what points them here.

| Quant | Reference size | Where it comes from |
| --- | ---: | --- |
| Q8_0 | 2.87 GB | `llama-quantize` from your F16 file |
| Q5_K_M | 1.94 GB | `llama-quantize` from your F16 file |
| Q4_K_M | 1.67 GB | `llama-quantize` from your F16 file |

The reference sizes are the ones LiquidAI publishes for the same three quants of this model, checked on Hugging Face when this suite was built. Your own files can differ by a few megabytes.

The tables below ship empty on purpose. Every number in them comes from your own run: `scripts/build_report.py` writes the same four tables to `results/benchmark_table.md`, and you copy them in here.

## Results

### Speed (full offload)

| Model | Quant | Size (GB) | pp512 t/s | tg128 t/s | TTFT ms (mean of 5) |
| --- | --- | ---: | ---: | ---: | ---: |
| LFM2.5-2.6B | Q8_0 |  |  |  |  |
| LFM2.5-2.6B | Q5_K_M |  |  |  |  |
| LFM2.5-2.6B | Q4_K_M |  |  |  |  |

### Offload sweep

| Model | Quant | NGL | Layers on GPU | pp512 t/s | tg128 t/s |
| --- | --- | ---: | ---: | ---: | ---: |
| LFM2.5-2.6B | Q8_0 | 0 | 0 of 30 |  |  |
| LFM2.5-2.6B | Q8_0 | 15 | 15 of 30 |  |  |
| LFM2.5-2.6B | Q8_0 | 99 | 30 of 30 |  |  |
| LFM2.5-2.6B | Q5_K_M | 0 | 0 of 30 |  |  |
| LFM2.5-2.6B | Q5_K_M | 15 | 15 of 30 |  |  |
| LFM2.5-2.6B | Q5_K_M | 99 | 30 of 30 |  |  |
| LFM2.5-2.6B | Q4_K_M | 0 | 0 of 30 |  |  |
| LFM2.5-2.6B | Q4_K_M | 15 | 15 of 30 |  |  |
| LFM2.5-2.6B | Q4_K_M | 99 | 30 of 30 |  |  |

### Quality

| Model | Quant | json_entities | summary_15_words | email_starters | logic_puzzle | bullet_rules | Pass rate |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| LFM2.5-2.6B | Q8_0 |  |  |  |  |  |  |
| LFM2.5-2.6B | Q5_K_M |  |  |  |  |  |  |
| LFM2.5-2.6B | Q4_K_M |  |  |  |  |  |  |

### Tool chaining

| Model | Quant | Tool template | Calls made | Tool chain |
| --- | --- | --- | --- | --- |
| LFM2.5-2.6B | Q8_0 |  |  |  |
| LFM2.5-2.6B | Q5_K_M |  |  |  |
| LFM2.5-2.6B | Q4_K_M |  |  |  |
