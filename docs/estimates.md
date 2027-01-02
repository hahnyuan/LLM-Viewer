[LLM Viewer](../README.md) / Reading a report

# Reading a report

## Why Block 4 spends 22.6 ms on routed experts

Run the [RTX 5090 example](../README.md#cli) with 4-bit weights, 60% compute and 75% memory bandwidth. The effective rates are 251.4 TFLOP/s and 1,344 GB/s. In **Block 4 → Routed experts**, prefill processes 16,384 tokens together. Each decode step processes just one. That difference changes which hardware limit matters.

| Phase | Work ÷ compute rate | Traffic ÷ bandwidth | Time per call | Calls |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 3.280 ms | 1.298 ms | **3.280 ms** | 1 |
| Decode | 0.200 µs | 9.423 µs | **9.423 µs** | 2,047 |

The Roofline model takes the longer time **in each phase**. Prefill hits the compute limit; decode hits the bandwidth limit. Adding the two contributions gives `3.280 ms + 2,047 × 9.423 µs ≈ 22.6 ms`. Taking the maximum only once, after adding up all the work and traffic, would miss the change in bottleneck.

![Routed experts on the Roofline chart and a breakdown of the 18.5 GB memory estimate](../figs/qwen4-roofline.png)

The routed experts in this block move 27.7 GB over the request. The **whole model** needs an estimated 18.5 GB on the device. Reading a weight twice adds traffic without allocating a second copy.

## From one block to a request

The graph shows each block in execution order. The CLI groups identical blocks to keep the trace short. In `trace.csv`, the group `4 · Sparse · MoE` has `repeat=10`: its first occurrence is block 4. Multiply each row’s cost by `repeat` once. The JSON summary already includes all repetitions.

| Stage | What the estimator counts | Tokens counted per replica |
| --- | --- | --- |
| `prefill` | Process the prompt and produce the first output token | Batch × prompt tokens, including image tokens |
| `decode` | Generate one token at the specified context length | Batch |
| `chat` | Prefill, then generate the remaining tokens | Batch × output tokens |

For the whole model, prefill produces the first output token in an estimated 371.0 ms. The viewer estimates the remaining 2,047 steps at a context length of 17,408 tokens and checks the final cache at 18,431. Total latency is about `371.0 ms + 2,047 × 1.1993 ms ≈ 2.83 s`. The API returns seconds and bytes; the viewer uses decimal units.

## Reading the three rates

For the same RTX 5090 example, the first token comes from prefill. That leaves 2,047 decode steps for 2,048 output tokens.

| Rate | Tokens divided by elapsed time | Estimate |
| --- | --- | ---: |
| Prefill | 16,384 input tokens ÷ 0.37103 s | 44,158 tok/s |
| Decode | 2,047 subsequent output tokens ÷ 2.45498 s | 834 tok/s |
| End to end | 2,048 output tokens ÷ 2.82601 s | 725 tok/s |

To compare with a benchmark that starts its timer **after the first token**, use Decode. For this example, set **Context tokens** to 17,408 in standalone Decode to match the midpoint used in Chat. At 16,384, Decode starts with a shorter context.

The model treats all 423 operator calls in this decode step as bandwidth-bound. At an assumed 1,344 GB/s, moving 1.612 GB takes 1.199 ms. Small kernels may sustain much less bandwidth, and the estimate omits kernel launch time, weight unpacking and token sampling. It assumes one output token per sequence per step, without speculative decoding.

## Settings and limits

| Setting | Interpretation in 0.6 |
| --- | --- |
| `w_bits`, `a_bits`, `kv_bits` | Choose 16, 8, 6, 5, 4, 3, 2, 1.58 or 1 bit independently for weights, activations and cached state. For example, `W4A8KV8` means 4-bit weights, 8-bit activations and an 8-bit cache. The 1.58 setting estimates average packed bits per value. |
| Weight metadata | Below 16 bits, the estimate includes 2 bytes of scale metadata per 128 weights. |
| Compute ceiling | If both weights and activations are 8 bits or narrower, the estimator uses the first available peak in this order: FP8, INT8, FP16. Wider formats use FP16 throughput. A selected width does not imply hardware support for that format. |
| `compute_efficiency`, `bandwidth_efficiency` | The API and CLI use fractions of peak, both 1 by default. Under **Hardware utilization**, the browser defaults to 60% compute and 75% bandwidth. These are assumptions, not measurements. |
| `flash` | Fused attention omits writes and reads of the full score matrix. This changes traffic and temporary storage, not the dense operation count. |
| `image_size` | Use `448` for a 448 × 448 image on a vision preset. Zero selects the text backbone alone. The vision estimate covers patches, encoder blocks and projection. |
| MoE routing | The estimator assumes uniform, independent routing across tokens. More tokens can touch more experts even when each token selects the same number. All local expert weights occupy memory. |
| `max_context` | Longest context whose cache fits at the current batch size with workspace held fixed, capped at the configured context limit. Allocator overhead and runtime workspaces can lower the actual limit. |

## Multiple devices

The device count is `TP × PP × DP`. Expert parallelism reuses these ranks. The memory breakdown comes from the stage with the largest footprint. See [parallel layouts](parallelism.md) for a worked eight-device example and [hardware profiles](hardware.md) for the per-device conventions.

Set `--link-gbps 100` for an effective one-way rate of 100 **GB/s** per rank. A zero rate skips transfer time even if the device lists a link speed. `--link-us` adds a startup delay in microseconds for each collective or pipeline hop. `--overlap` hides a fraction of the shorter of communication time and operator time.

## Presets and local configurations

List IDs with `python3 -m llm_viewer models` and `python3 -m llm_viewer hardware`. The [model library](https://llm-viewer.com/#models) links to the source configurations. **AA** marks 13 open-weight models selected from the [Artificial Analysis homepage](https://artificialanalysis.ai/) on January 1, 2027.

Pass a local `config.json` or `params.json` file as `--model`. A directory argument looks for `config.json`. Check the layer types and dimensions against the model before using the result. Counts can differ from published totals when a checkpoint includes auxiliary predictors, audio encoders or n-gram tables.

[Configuration parser](../catalog.py) · [Operator formulas](../operators.py) · [Request totals](../inference.py) · [Device specifications](../devices.json)
