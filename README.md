# LLM-Viewer

<img src="figs/eye.png" alt="LLM-Viewer" width="50"/>


LLM-Viewer visualizes large language model inference and estimates compute,
memory traffic and latency on different hardware using a Roofline model.

**[Open the viewer](https://llm-viewer.com)** · [Compare runs](https://llm-viewer.com/#compare) · [Browse models](https://llm-viewer.com/#models) · [Methodology](https://llm-viewer.com/#docs)

## 0.5 · Offline analysis

The viewer reads 58 architecture presets without downloading weights. The AA label marks 13 open-weight releases identified in the [Artificial Analysis homepage](https://artificialanalysis.ai/) snapshot of January 1, 2027. It identifies the source of the selection, not a benchmark score or a license. Open a model’s source link to inspect its configuration.

```bash
# From the repository root with Python 3.11+
python3 -m llm_viewer models
python3 -m llm_viewer hardware
python3 -m llm_viewer analyze --model Qwen/Qwen4-35B-A3B --hardware nvidia_H100_SXM --prompt 2048 --output 128 --w-bits 8 --csv trace.csv
```

```python
from llm_viewer import Analyzer

model = Analyzer("Qwen/Qwen4-35B-A3B", "nvidia_H100_SXM")
for result in model.sweep("batch", [1, 4, 8], prompt=2048, output=128):
    print(result["summary"]["throughput"])
```

Use a preset ID or a local configuration file. The Python report and CLI `--full` JSON group matching layers and list their positions. Operations and traffic describe one rank per stage, summed along the pipeline. Memory assumes even placement; capacity limits exclude allocator overhead and unmodeled workspace. The context limit holds workspace fixed and searches for the longest cache that fits. Compare the estimates with measurements before sizing a deployment.

The model is analytical. It assumes uniform expert routing, an average decode context, and two scale bytes per 128 low-bit weights. Image size enables a square-patch vision estimate; zero models the text backbone alone. Published counts may include components outside the estimate, such as auxiliary predictors, audio encoders and n-gram tables. Accelerator figures are dense peaks or documented approximations, not measured rates.

We invite you to read our paper [LLM Inference Unveiled: Survey and Roofline Model Insights](https://arxiv.org/pdf/2402.16363.pdf).
In this paper, we provide a comprehensive analysis of the latest advancements in efficient LLM inference using LLM-Viewer. 

## Workflow

![LLM-Viewer Workflow](figs/workflow.svg)

As shown in the Figure, the workflow consists of the following steps:

1. Input the LLM and gather essential information about each layer, including the computation count, input and output tensor shapes, and data dependencies.
2. Provide input for the hardware and generate a roofline model that takes into account the computation capacity and memory bandwidth of the hardware.
3. Configure the inference settings, such as the batch size, prompt token length, and generation token length.
4. Configure the optimization settings, such as the quantization bitwidth, utilization of FlashAttention, decoding methods, and other system optimization techniques.
5. Use the LLM-Viewer Analyzer to analyze the performance of each layer based on the roofline model and layer information. It also tracks the memory usage of each layer and calculates the peak memory consumption based on data dependencies. The overall network performance of the LLM can be obtained by aggregating the results of all layers.
6. Generate a report that provides information such as the maximum performance and performance bottlenecks of each layer and the network, as well as the memory footprint. The report can be used to analyze curves, such as batch size-performance and sequence length-performance curves, to understand how different settings impact performance.
7. Access the LLM-Viewer web viewer for convenient visualization of the network architecture and analysis results. This tool facilitates easy configuration adjustment and provides access to various data for each layer.

## Web Usage

For local use, start the API from the repository root. In a second terminal, follow the [web client instructions](frontend/README.md). The API accepts JSON at `POST /api/analyze` and lists presets at `GET /api/catalog`. The legacy endpoints remain available.

```bash
python3 -m pip install -r deploy/requirements.txt
LLM_VIEWER_OFFLINE=1 python3 viewer_api.py
```

## Legacy CLI (0.4 compatibility)

Clone the LLM-Viewer repository from GitHub: 
```git clone https://github.com/hahnyuan/LLM-Viewer.git   ```

Install the dependencies (Python 3.10+). The analyzer reads model configuration only; no GPU, model weights or PyTorch installation is required.

```bash
python3 -m pip install -r requirements.txt
```

Start with the public OPT example. For gated models such as Llama 2, request access on the model page, then authenticate locally with `hf auth login` (older clients: `huggingface-cli login`). A 403 usually means the account lacks access or the token is missing.

To analyze an LLM using LLM-Viewer in command line interface (cli), run the following command:

```bash
python3 analyze_cli.py facebook/opt-125m nvidia_A6000
python3 analyze_cli.py meta-llama/Llama-2-7b-hf nvidia_A6000 --batchsize 1 --seqlen 2048
python3 analyze_cli.py meta-llama/Llama-2-13b-hf nvidia_A6000 --batchsize 16 --seqlen 2048
python3 analyze_cli.py meta-llama/Llama-2-13b-hf nvidia_A6000 --batchsize 1 --seqlen 8192

# DiT models
python3 analyze_cli.py DiT-XL/2 nvidia_A6000 --batchsize 1 --seqlen 256 --source DiT
```

NOTE: The time estimated by the roofline model represents the theoretical performance that the hardware can achieve. 
The purpose of creating this tool is to help readers gain a clearer understanding of the key factors that influence LLM inference. 
Only the relative relationships can be referenced. 

### Generation latency and throughput

```bash
python3 analyze_gen_cli.py facebook/opt-125m nvidia_A100 --promptlen 128 --seqlen 256 --batchsize 4
```

```python
from model_analyzer import ModelAnalyzer

model = ModelAnalyzer("facebook/opt-125m", "nvidia_A100")
print(model.analyze_generate_task(prompt_len=128, gen_len=256, batchsize=4))
```

Both the CLI and Web Chat count the first output token at prefill, then run
255 decode steps in this example. Throughput is 4 × 256 divided by total seconds.
Chat sums operations, traffic and time, but reports maximum resident memory.
Each memory component is its own maximum and may peak at a different step.
A single decode analysis takes the context length **including** its current KV.

### Comparing hardware and measurements

By default the analyzer uses peak compute and bandwidth. For sensitivity
analysis, both CLIs accept `--compute-efficiency 0.6 --bandwidth-efficiency 0.8`
(example values, not measurements). In Python, pass `compute_efficiency`
and `bandwidth_efficiency` to `ModelAnalyzer`. Estimate them separately from
sustained throughput and bandwidth on your target system, divided by the
corresponding hardware peaks. Validate on different prompts and batch sizes.
Low-bit workloads use the INT8 peak when all three precisions are at most
8 bits; this is not a native INT4/INT2 throughput estimate.
These global factors cannot capture kernel choice, scheduling, contention or
launch overhead. Hardware rankings and absolute latencies still need validation
with the same runtime, precision, parallelism and workload.

### Counting attention work and traffic

- `load_act`, `store_act` and KV fields are **bytes transferred**, not live
  activations saved for training. Q, K and V are separate projections here:
  each reads the hidden state once (2 × batch × sequence × hidden bytes
  for FP16). Q writes an activation; K and V write the KV cache using their
  own precision and head count. A fused QKV kernel can share input reads.
- Both attention paths use the same dense QK and PV operation counts and
  approximate softmax as five operations per score. The FlashAttention
  option changes modeled traffic: it avoids materializing the score matrix
  in HBM, accounts for repeated KV tile reads and charges initialization
  and writeback of one output buffer. The tile estimate uses the hardware
  buffer field as a proxy, not a measured kernel launch configuration.
- Online softmax can update running maxima and normalizers and rescale
  partial outputs per tile. These extra operations and causal tile skipping
  are not simulated. Extra arithmetic does not necessarily increase runtime:
  each operator costs `max(OPs / peak_OPS, bytes / bandwidth)`. In a
  bandwidth-bound kernel, reduced traffic can outweigh added arithmetic.
- Footprints estimate live out-of-place block activations in graph order,
  a full KV cache and projection weights including the LM head. Embedding
  lookups, allocator overhead, scratch workspaces and kernel fusion outside
  the specified attention path are not simulated.

### Tensor parallelism

`--tp-size 2 --link-gbps 100` models a 100 **GB/s** effective one-way link per
rank. Each block adds two in-place ring all-reduces after the attention output
and FFN down projections. Each sends `2 × (TP − 1) / TP × activation bytes`
per rank. Times are added without overlap or startup latency. The default
link rate of zero reports traffic only and omits communication time.
TP shards attention and FFN, but replicates the output head. TP must divide
both query and KV head counts; KV replication is not modeled.

### Are multimodal models supported?

The built-in LLM adapters cover text decoders. For a model such as LLaVA,
you can analyze a compatible **text backbone only** by using its standalone
configuration and including projected image tokens in the prompt length.
This excludes the vision encoder and projector. The separate DiT example
does not model a full VLM or a robotics action decoder. See
[the VLA proposal](https://github.com/hahnyuan/LLM-Viewer/pull/27) for work
on those pipelines outside this release.

### Local and custom models

Point the CLI at a Hugging Face ID or a directory with `config.json`. The
`model_type` field selects the adapter, independently of the directory name.
Dense Qwen2/2.5 models use the Llama-style block; projection biases, RoPE and
sliding-window effects are not modeled. The web selector lists presets only.

```bash
python3 analyze_cli.py /data/Qwen2.5-7B-Instruct nvidia_A6000
python3 analyze_cli.py /data/my-model nvidia_A100 --config_file configs/Llama.py
```

Use the second form only for a compatible architecture. For a new model, copy
[the Llama adapter](configs/Llama.py), map its dimensions, define per-rank
linear layers and the two layer graphs in execution order, and adapt the
output projection. Pass your trusted local Python file to `--config_file`.
The analyzer currently expects a decoder-style block with the built-in operator
names. New operator types require changes to `ModelAnalyzer`.

## Citation

If you are using LLM-Viewer in your research, please cite our paper:

```
@misc{yuan2024llm,
      title={LLM Inference Unveiled: Survey and Roofline Model Insights}, 
      author={Zhihang Yuan and Yuzhang Shang and Yang Zhou and Zhen Dong and Chenhao Xue and Bingzhe Wu and Zhikai Li and Qingyi Gu and Yong Jae Lee and Yan Yan and Beidi Chen and Guangyu Sun and Kurt Keutzer},
      year={2024},
      eprint={2402.16363},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```