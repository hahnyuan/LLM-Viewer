[LLM Viewer](../README.md) / [Parameter reference](reference.md)

# Parallel inference

Count **TP × PP × DP** device ranks. EP changes how routed experts occupy those ranks. It does not allocate another set of devices. Before 0.6, the viewer multiplied by EP as well. Recheck any older result with EP greater than one.

## Eight ranks, three expert layouts

The [Qwen4 preset](https://llm-viewer.com/#models) has 256 routed experts per MoE layer. Each expert has an intermediate width of 512. With TP = 8 and PP = DP = 1, changing EP redistributes the same weights:

| TP | EP | Expert TP | Experts per rank | Local expert width | Devices |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 8 | 256 | 64 | 8 |
| 8 | 4 | 2 | 64 | 256 | 8 |
| 8 | 8 | 1 | 32 | 512 | 8 |

```sh
python3 -m llm_viewer analyze \
  --model Qwen/Qwen4-35B-A3B --hardware nvidia_H100_SXM \
  --tp 8 --ep 4 --pp 1 --dp 1 --link-gbps 100 --full
```

Inspect `Routed experts` in the first decoder block. The weight shape is `64 × 3 × 2048 × 256`: local experts, projections, hidden width and local intermediate width. The router still scores all 256 experts. Shared experts use TP.

## Mapping ranks

| Setting | What changes |
| --- | --- |
| Tensor parallelism (TP) | Splits attention and dense projections. At EP = 1 it also splits each routed expert. KV heads split or replicate evenly. |
| Expert parallelism (EP) | Divides the expert list. EP must divide the routed expert count and TP × DP. Use EP = 1 on dense models. |
| Pipeline parallelism (PP) | Assigns contiguous blocks to stages. Earlier stages take the remainder, one block each. Each stage must have at least one block. |
| Data parallelism (DP) | Each attention replica receives its own batch. Total batch is `batch × DP`. An expert group may span several replicas. |

The viewer places as much of each expert group as possible inside an attention TP group. **Expert TP** is `TP / gcd(TP, EP)`. **Expert DP** is `TP × DP / (Expert TP × EP)`. These rules describe the viewer’s placement policy. Framework defaults differ.

For example, TP = 1, DP = 8 and EP = 8 put eight attention replicas on eight devices. They route their tokens to one expert group. With EP = 1 instead, each replica holds all experts. Both cases use eight devices.

## Reading the report

- **Memory:** the first stage holds the embedding and any vision encoder; the last holds the output head. A weight shared across stages needs a copy on each. The summary shows the largest stage footprint per rank. The `pipeline` array gives all stages in order.
- **Work:** the report follows one rank per stage through a single batch, without pipeline interleaving. Expert load assumes uniform routing. Fractional rows in the graph are rank averages. Real routing skew can increase latency.
- **Communication:** EP dispatches and combines token assignments. Expert TP reduces partial outputs. Where ranks split source tokens, a gather restores the output. The model uses ring collectives and one effective link rate. At zero GB/s, only configured startup delays count.

## Framework conventions

- [TensorRT-LLM: MoE performance](https://nvidia.github.io/TensorRT-LLM/developer-guide/moe-perf-guide.html) distinguishes splitting expert matrices from distributing whole experts.
- [SGLang: parallel groups](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/distributed/parallel_state.py) describes how expert and tensor groups share ranks.
- [vLLM: expert parallel deployment](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/) uses `EP = TP × DP` with expert parallelism enabled. Without EP, vLLM can shard experts across TP × DP; the viewer instead keeps independent replicas at EP = 1.
- [Megatron Core: parallel folding](https://docs.nvidia.com/megatron/moe) describes separate attention and expert grids. The viewer omits context parallelism and training state.
