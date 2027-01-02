# Changelog

## v0.6.2 · 2027-01-02

Chat now shows **Decode speed** first, with Prefill just below it. Compare opens on Decode when available. The README and both pages explain why theoretical estimates can differ from benchmarks.

The viewer now defaults to 60% of peak compute and 75% of peak memory bandwidth. The viewer, API and CLI add 1 µs per local operator call for [kernel launches](docs/estimates.md#kernel-launch-overhead). Set **Kernel launch overhead** to 0 or pass `--kernel-launch-us 0` to omit this cost. Older shared links keep their original estimates.

## v0.6.1 · 2027-01-02

Chat now shows prompt processing speed and generation speed separately. In the [RTX 5090 example](docs/estimates.md#reading-the-three-rates), Decode is estimated at 912 tok/s after the first token. The previous 798 tok/s figure includes prefill and now appears under Total time. The timing model is unchanged.

Compare, browser exports and the CLI and API summaries include both rates. A request for one output token shows no decode rate because prefill already produces that token.

## v0.6.0 · 2027-01-02

**Recheck saved MoE estimates with EP greater than 1.** Device count is now TP × PP × DP. EP redistributes routed experts across those ranks. With TP = EP = 8 and PP = DP = 1, the viewer now counts 8 devices instead of 64. Each rank holds one eighth of the routed experts at full width. The [parallelism guide](https://github.com/hahnyuan/LLM-Viewer/blob/v0.6.0/docs/parallelism.md) explains the layout and per-stage memory estimates.

Filter models by total parameters. The [hardware catalog](https://llm-viewer.com/#hardware) keeps 99 selectable profiles in 89 rows. Select a version and open Sources for specifications and calculation notes. The [v0.5.5 archive](https://github.com/hahnyuan/LLM-Viewer/tree/v0.5.5/examples) preserves the paper notebooks.

## v0.5.5 · 2027-01-02

Search models and hardware by name or vendor in the new selection dialogs. Filter the 99 device profiles by class and keep selections across filters when comparing devices. The catalog adds 20 Apple GPU configurations, 12 Intel GPU configurations and 8 AMD Radeon cards. The Atlas preset has been removed. The [README](https://github.com/hahnyuan/LLM-Viewer/blob/v0.5.5/README.md) now introduces the browser GUI and the offline CLI separately.

## v0.5.4 · 2027-01-01

The web viewer starts at 70% of peak compute and 82% of peak memory bandwidth. All settings stay visible, with hardware utilization above parallelism. Hover over a field or search the [75-entry reference](https://llm-viewer.com/#docs). Repeated analyses reuse recent results in the tab, and a sweep sends up to 16 configurations in one request.

## v0.5.3 · 2027-01-01

The web demo opens with 4-bit weights on an RTX 5090 (W4A16KV16). Select a preset or set each width separately: 16, 8, 6, 5, 4, 3, 2, 1.58 or 1 bit. The model heading shows the active combination. **Parallelism** opens by default. **Hardware utilization** has its own panel and uses percentages; the API still accepts fractions of peak.

## v0.5.2 · 2027-01-01

The web viewer now starts with a GeForce RTX 5090, 16,384 prompt tokens and 2,048 output tokens. When a request exceeds device memory, the viewer shows the shortfall and suggests a setting to try. The [worked example](https://github.com/hahnyuan/LLM-Viewer/blob/v0.5.2/README.md) follows one request from the memory warning to the operators in Block 4. CLI and API defaults are unchanged.

## v0.5.1 · 2027-01-01

Browse 58 models and 60 hardware profiles by vendor and release date. The graph now opens on the full network in execution order. Select a block to inspect its operators, then return to the same node. Separate lanes keep long connections clear, and the new site icon refines the original LLM Viewer eye.

## v0.5.0 · 2027-01-01

LLM Viewer 0.5 adds 58 offline model presets, rank-local operator traces, expert routing, recurrent state and image estimates. Compare saved runs, sweep one input or export a trace from the dependency-free [web viewer](https://llm-viewer.com). Use `python3 -m llm_viewer analyze --full` from a checkout for the same engine. Estimates are theoretical. The 0.4 compatibility endpoints retain their original accounting; results across engines can differ.

## v0.4.1 · 2027-01-01

Maintenance has resumed. This release corrects inference estimates and makes the viewer easier to run locally. **Recompute older reports before comparing versions.**

- Chat reports peak resident memory, preserves prefill results and counts the first generated token at prefill. The Web and CLI now use the same steps (#2, #29).
- Fixed FlashAttention output sizes, GQA query traffic, MLP and output projection costs, and block activation lifetimes (#16, #19, #23, #26).
- Tensor parallelism uses rank-local attention and shows two ring all-reduces per block. Set `--link-gbps` in GB/s to include communication time (#21).
- Load dense Qwen2/2.5 and local Hugging Face configurations by model type. The CLI no longer needs PyTorch (#8, #9, #15, #28).
- Added optional compute and bandwidth efficiencies, clarified attention assumptions and documented local startup (#4, #18, #20, #24).

See the [README](https://github.com/hahnyuan/LLM-Viewer/blob/v0.4.1/README.md) for usage and limitations. The hosted API is currently unavailable. Full VLM/VLA pipelines are outside this release (#17, #27).

Thanks to the issue reporters and to @PradeepKadubandi for the FlashAttention correction proposed in #27.
