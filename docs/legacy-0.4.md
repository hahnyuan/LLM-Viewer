[LLM Viewer](../README.md) / Compatibility

# Running the 0.4 scripts

The [six original notebooks](https://github.com/hahnyuan/LLM-Viewer/tree/v0.5.5/examples) are archived with their source tree. Use the v0.5.5 tag to inspect them. They rely on older model adapters and local paths; check the proxy settings and output directory before running them. For new experiments, start with [the current CLI example](../README.md#cli). Record the Git commit with your results: the two engines use different formulas.

## Installation

The scripts below still work from the current repository root. The legacy scripts use Transformers to fetch model configurations. For gated repositories, request access from the model owner and sign in with `hf auth login`.

```sh
python3 -m pip install -r requirements.txt
python3 analyze_cli.py facebook/opt-125m nvidia_A6000 --batchsize 1 --seqlen 2048
python3 analyze_gen_cli.py facebook/opt-125m nvidia_A100 --promptlen 128 --seqlen 256 --batchsize 4
```

The first script writes separate prefill and decode CSV files under `output/`. The second prints first-token latency, total time and throughput. Here `--seqlen 256` means 256 **output** tokens per sequence, including the first token from prefill.

## Local configurations

```sh
python3 analyze_cli.py /data/Qwen2.5-7B-Instruct nvidia_A6000
python3 analyze_cli.py /data/my-model nvidia_A100 --config_file configs/Llama.py
python3 analyze_cli.py DiT-XL/2 nvidia_A6000 --seqlen 256 --source DiT
```

For a local Hugging Face directory, `model_type` selects the adapter. Use `--config_file` only if the model matches that Python adapter. To write one, start with [`configs/Llama.py`](../configs/Llama.py) and check the projection widths, layer graphs and output head. The DiT example uses [local parameters](../model_params/DiT.py).

## Differences that affect results

| Setting | 0.4 scripts | Current CLI |
| --- | --- | --- |
| Batch and lengths | `--batchsize`, `--promptlen`, `--seqlen` | `--batch`, `--prompt`, `--output` |
| Attention | `--use_flashattention` opts in | `--no-flash` opts out |
| Decode loop | Calculate each step | Estimate at the midpoint and check the final cache separately |
| Tensor parallelism | `--tp-size`; split query and KV heads, replicate the output head | `--tp`; allow compatible KV replication and split the output head |
| Low-bit compute | Use the INT8 peak when weights, activations and KV are all at most 8 bits | Use weight and activation widths to select a [compute ceiling](estimates.md#settings-and-limits) |
| Images | Standalone DiT example | `--image-size` adds a vision estimate to compatible presets |

The original HTTP paths are `GET /get_avaliable` (spelling preserved) and `POST /get_graph`. The [current API](../frontend/README.md#http-api) uses a different request body and returns grouped operator costs.
