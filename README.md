# <img src="frontend/mark.svg" width="34" height="34" alt=""> LLM Viewer

**[Open GUI](https://llm-viewer.com/)** · [CLI](#cli) · [Run locally](frontend/README.md) · [Paper](https://arxiv.org/abs/2402.16363)

> [!IMPORTANT]
> **Quick theoretical estimates for academic research.** These figures are not benchmark results. Actual latency and throughput can differ substantially due to system and operator optimizations, such as request batching and kernel fusion.

LLM Viewer estimates inference latency and memory use from model and hardware specifications. The **GUI** lets you inspect individual operators in a browser. The **CLI** runs the same Roofline calculations offline and exports the results. Neither needs a GPU or model weights.

## GUI

[Open the viewer](https://llm-viewer.com/) and click **Model** or **Hardware**. Filter by vendor or type a name, model ID or memory size. For example, open **Hardware**, choose **Consumer**, then search for `5090`. Select a row to update the estimate.

![Qwen4 35B A3B, block 4. Routed experts take an estimated 24.6 ms.](figs/qwen4-block.png)

**Qwen4 35B A3B on a 32 GB RTX 5090.** The demo starts with 4-bit weights and 16-bit activations and cache (W4A16KV16). Open **Block 4 → Routed experts** to see the graph above. Switching to 8-bit weights raises the memory estimate from 18.5 GB to 35.8 GB, beyond the card’s capacity.

In **Chat**, **Decode speed** shows how fast the model generates tokens after the first one. The **Prefill** line beneath it shows how fast the model reads the prompt. **Total time** covers both phases. The rate below it counts all output tokens over that time. Under **Hardware utilization**, set **Kernel launch overhead (µs)** to 0 to see the Roofline estimate without launch costs.

To compare GPUs, open [Compare](https://llm-viewer.com/#compare). Under **Vary**, choose **Hardware**, select the devices, then click **Apply selection** and **Run sweep**. The chart starts with **Decode** when available. Choose **Prefill** to compare prompt processing rates.

## CLI

Use Python 3.11 or newer. The CLI runs from the repository root with just the standard library. List the available IDs, then reproduce the GUI example:

```sh
git clone https://github.com/hahnyuan/LLM-Viewer.git
cd LLM-Viewer
python3 -m llm_viewer models
python3 -m llm_viewer hardware

python3 -m llm_viewer analyze \
  --model Qwen/Qwen4-35B-A3B --hardware nvidia_RTX5090 \
  --prompt 16384 --output 2048 --w-bits 4 --csv trace.csv \
  --compute-efficiency 0.60 --bandwidth-efficiency 0.75 --kernel-launch-us 1
```

The command prints a JSON summary and writes one row per operator in each block group to `trace.csv`. [See how the viewer gets 24.6 ms](docs/estimates.md) for the routed experts in Block 4.

### Sweep batch size in Python

```python
from llm_viewer import Analyzer

model = Analyzer("Qwen/Qwen4-35B-A3B", "nvidia_RTX5090")
batches = [1, 4, 8]
runs = model.sweep(
    "batch", batches, prompt=16384, output=2048, w_bits=4,
    compute_efficiency=0.60, bandwidth_efficiency=0.75, kernel_launch_us=1,
)

for batch, run in zip(batches, runs):
    s = run["summary"]
    print(f"Batch {batch}: prefill {s['prefill_throughput']:,.0f} tok/s, "
          f"decode {s['decode_throughput']:,.0f} tok/s, "
          f"end to end {s['throughput']:,.0f} tok/s")
```

| Batch size | 1 | 4 | 8 |
| :--- | ---: | ---: | ---: |
| First token (ms) | 371 | 1,484 | 2,967 |
| Total time (s) | 3.69 | 7.77 | 12.89 |
| Prefill (input tok/s) | 44,108 | 44,162 | 44,171 |
| Decode (output tok/s) | 616 | 1,304 | 1,650 |
| End to end (output tok/s) | 555 | 1,055 | 1,271 |
| Peak memory (GB) | 18.49 | 20.47 | 23.11 |

These [Roofline estimates](docs/estimates.md#reading-the-three-rates) use 60% of peak compute, 75% of peak bandwidth and 1 µs per kernel launch. They sum tokens across the batch. At batch size 8, 1,650 decode tok/s works out to about 206 tok/s per sequence. Actual speeds depend on the inference engine and the quantization format.

## Reference

| Task | Where to start |
| --- | --- |
| Find a preset ID | [Models](https://llm-viewer.com/#models) · [Hardware](https://llm-viewer.com/#hardware) |
| Look up a setting or metric | [Search Docs](https://llm-viewer.com/#docs) · [Full reference](docs/reference.md) |
| Check a device specification | [Hardware sources and variants](docs/hardware.md) |
| Plan a multi-device run | [Parallelism and rank counts](docs/parallelism.md) |
| Read a trace or check assumptions | [How estimates work](docs/estimates.md) |
| Run the web app or call the HTTP API | [Local setup](frontend/README.md) |
| Revisit a paper notebook or a 0.4 script | [Legacy guide](docs/legacy-0.4.md) · [Archived notebooks](https://github.com/hahnyuan/LLM-Viewer/tree/v0.5.5/examples) |
| Check what changed | [Changelog](CHANGELOG.md) |

## Citation

[LLM Inference Unveiled: Survey and Roofline Model Insights](https://arxiv.org/abs/2402.16363) describes the original analysis.

<details>
<summary>BibTeX</summary>

```bibtex
@misc{yuan2024llm,
      title={LLM Inference Unveiled: Survey and Roofline Model Insights},
      author={Zhihang Yuan and Yuzhang Shang and Yang Zhou and Zhen Dong and Chenhao Xue and Bingzhe Wu and Zhikai Li and Qingyi Gu and Yong Jae Lee and Yan Yan and Beidi Chen and Guangyu Sun and Kurt Keutzer},
      year={2024},
      eprint={2402.16363},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```

</details>

[MIT license](LICENSE)
