# <img src="frontend/mark.svg" width="34" height="34" alt=""> LLM Viewer

**[Open viewer](https://llm-viewer.com/)** · [Compare](https://llm-viewer.com/#compare) · [Run locally](frontend/README.md) · [Paper](https://arxiv.org/abs/2402.16363)

LLM Viewer uses a Roofline model to estimate inference latency and memory use. Open a block to see which operators take the most time and whether compute or memory bandwidth limits them. You don’t need a GPU or model weights.

![Qwen4 35B A3B, block 4. Routed experts take an estimated 16.4 ms.](figs/qwen4-block.png)

**Qwen4 35B A3B on a 32 GB RTX 5090.** The demo starts with 4-bit weights and 16-bit activations and cache (W4A16KV16). Open **Block 4 → Routed experts** to see the graph above. Switching to 8-bit weights raises the memory estimate from 18.5 GB to 35.8 GB, beyond the card’s capacity.

## Reproduce this run

Use Python 3.11 or newer. The CLI runs from the checkout with just the standard library.

```sh
git clone https://github.com/hahnyuan/LLM-Viewer.git
cd LLM-Viewer
python3 -m llm_viewer analyze \
  --model Qwen/Qwen4-35B-A3B --hardware nvidia_RTX5090 \
  --prompt 16384 --output 2048 --w-bits 4 --csv trace.csv
```

The command prints a JSON summary and writes one row per operator in each block group to `trace.csv`. [See how the viewer gets 16.4 ms](docs/estimates.md) for the routed experts in Block 4.

## Change the batch size

```python
from llm_viewer import Analyzer

model = Analyzer("Qwen/Qwen4-35B-A3B", "nvidia_RTX5090")
batches = [1, 4, 8]
runs = model.sweep("batch", batches, prompt=16384, output=2048, w_bits=4)

for batch, run in zip(batches, runs):
    s = run["summary"]
    print(f"{batch:2d}  {s['ttft'] * 1000:5,.0f} ms  {s['latency']:.2f} s  "
          f"{s['throughput']:5,.0f} tok/s  {s['memory'] / 1e9:.2f} GB")
```

| Batch size | 1 | 4 | 8 |
| :--- | ---: | ---: | ---: |
| First token (ms) | 228 | 913 | 1,826 |
| Total time (s) | 2.07 | 4.97 | 8.62 |
| Output tok/s | 990 | 1,647 | 1,900 |
| Peak memory (GB) | 18.49 | 20.47 | 23.11 |

Raising the batch size from 1 to 8 nearly doubles throughput, but the wait for the first token grows from 228 ms to 1.83 s. These are Roofline estimates, not benchmark results.

## Reference

| Task | Where to start |
| --- | --- |
| Find a preset ID | [Models](https://llm-viewer.com/#models) · [Hardware](https://llm-viewer.com/#hardware) |
| Read a trace or check assumptions | [How estimates work](docs/estimates.md) |
| Run the web app or call the HTTP API | [Local setup](frontend/README.md) |
| Revisit a paper notebook or a 0.4 script | [Legacy guide](docs/legacy-0.4.md) · [Notebooks](examples/) |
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
