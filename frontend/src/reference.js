// Each row contains a stable key, the label, a short hint and optional detail for Docs.
export const sections = [
  ['Workload', [
    ['model', 'Model', 'Select the architecture to analyze. The viewer reads shapes and layer counts without loading model weights.', 'Find the configuration link under Models. Two checkpoints in the same family can have different attention layers or expert counts.'],
    ['hardware', 'Hardware', 'Choose a device profile. Its memory capacity, bandwidth and compute rates apply to each rank.', 'Use Custom device to enter your own specifications. A device can be a GPU or another accelerator.'],
    ['chat', 'Chat', 'Estimate the full request: prefill produces the first token, then decode produces the rest.', 'For 2,048 output tokens, the viewer estimates 2,047 decode steps at the midpoint of the context range. It checks the cache at the final length.'],
    ['prefill', 'Prefill', 'Process the prompt in one pass and produce the first output token.', 'Throughput counts input tokens in this mode. Output length does not affect prefill.'],
    ['decode', 'Decode', 'Estimate one generation step at the specified context length, including the current token.', 'The step reads cached state. It does not process the entire prompt again.'],
    ['batch', 'Batch size', 'Number of sequences in each attention replica’s batch.', 'Larger batches can reuse weights across sequences. They also need more memory for activations and cached state.'],
    ['prompt', 'Prompt tokens / Context tokens', 'Input tokens per sequence in Chat and Prefill, or the current context length for one Decode step.', 'The image tokens from a nonzero image size are added separately.'],
    ['output', 'Output tokens', 'Tokens generated per sequence, including the first token from prefill. Used only in Chat.'],
    ['image_size', 'Image side (px)', 'Side length of one square image per sequence. Set it to zero to analyze text alone.', 'For a vision preset, the estimate includes patch embedding, encoder blocks and image projection. Decode retains the vision weights but skips the encoder work.']
  ]],
  ['Precision', [
    ['precision', 'Precision preset', 'Set three widths at once. W4A8KV8 means 4-bit weights, 8-bit activations and an 8-bit cache.', 'Each field accepts 16, 8, 6, 5, 4, 3, 2, 1.58 or 1 bit. At 1.58 bits, each packed value takes 1.58 bits on average. A width alone does not guarantee native kernel support.'],
    ['w_bits', 'Weights', 'Bits per stored model weight. Lower widths reduce parameter storage and weight traffic.', 'Below 16 bits, the model adds two bytes of scale metadata per 128 weights.'],
    ['a_bits', 'Activations', 'Bits per intermediate value. This affects temporary storage and memory traffic.', 'When weights and activations are both at most 8 bits, the compute ceiling uses the first available rate: FP8, INT8, then FP16. Otherwise it uses FP16.'],
    ['kv_bits', 'KV / state', 'Bits per cached key, value or recurrent state element. A smaller KV cache can leave room for a longer context.', 'The cache width does not select the compute ceiling.'],
    ['flash', 'FlashAttention', 'Avoid storing the full attention score matrix in device memory.', 'The estimate reduces temporary storage and traffic. It keeps the same attention operation count and does not model kernel-specific tiling.']
  ]],
  ['Hardware utilization', [
    ['compute_efficiency', 'Compute (% of peak)', 'Share of peak compute available to operators. At 60%, a 100 TFLOP/s device supplies 60 TFLOP/s.', 'The web default is 60%. For peak Roofline estimates, set both percentages to 100 and launch overhead to 0. This is an assumption, not a reading from a GPU monitor.'],
    ['bandwidth_efficiency', 'Memory bandwidth (% of peak)', 'Share of peak device memory bandwidth available to operators. It does not change memory capacity or link speed.', 'The web default is 75%. On an RTX 5090, 1,792 GB/s × 0.75 gives 1,344 GB/s.'],
    ['kernel_launch_us', 'Kernel launch overhead (µs)', 'Average launch time that adds to each local operator call. Set it to 0 for a pure Roofline estimate.', 'The default is 1 µs. Each local operator counts as one launch, even when it processes a batch. A real engine may fuse several operators or split one into multiple kernels. Link startup is separate.']
  ]],
  ['Parallelism', [
    ['tp', 'TP · Tensor parallelism', 'Split attention and dense projections over TP ranks. With EP set to 1, TP also splits each routed expert.', 'The query heads, output groups and dense widths must divide evenly across TP ranks. KV heads must split or replicate evenly.'],
    ['ep', 'EP · Expert parallelism', 'Distribute routed experts across existing ranks. EP does not add devices.', 'EP must divide both the routed expert count and TP × DP. At TP 8 and EP 4, each rank holds one quarter of the experts, each split two ways. Shared experts use TP.'],
    ['expert_tp', 'Expert TP (ETP)', 'Ranks that split the matrices of a single routed expert.', 'The viewer groups experts within attention TP first. ETP = TP ÷ gcd(TP, EP). With TP 8 and EP 8, each local expert has its full width.'],
    ['expert_dp', 'Expert DP (EDP)', 'Number of independent expert groups per pipeline stage.', 'ETP × EP × EDP = TP × DP. For TP 1, DP 8 and EP 8, eight attention replicas send tokens to one group of experts.'],
    ['pp', 'PP · Pipeline parallelism', 'Assign consecutive blocks to pipeline stages. Earlier stages take one extra block when the split is uneven.', 'The first stage holds the embedding and any vision encoder. The last holds the output head. Latency follows a single batch across all stages.'],
    ['peak_stage', 'Peak stage', 'The pipeline stage with the largest estimated per-device memory footprint. Stage numbering starts at 1.', 'The memory breakdown describes this stage. The JSON pipeline array lists every stage in execution order.'],
    ['dp', 'DP · Data parallelism', 'Run a separate batch on each attention replica. Total batch size is Batch size × DP.', 'When EP spans attention groups, replicas share experts. Otherwise they run independently.'],
    ['layout', 'Example · 8 devices', 'For 256 routed experts and TP 8, change EP from 1 to 4 to 8. All three layouts use eight devices if DP and PP are 1.', 'Each rank holds 256, 64 or 32 experts respectively, with 1/8, 1/2 or all of each expert’s width. EP must divide TP × DP. Routing assumes uniform assignments, so fractional rows in the graph are averages.'],
    ['link_gbps', 'Link (GB/s)', 'Effective one-way bandwidth per rank between devices. Zero skips transfer time.', 'Use a sustained one-way rate rather than a bidirectional sum. The same link rate applies to collectives and pipeline transfers.'],
    ['link_us', 'Link startup (µs)', 'Fixed delay per collective or pipeline hop, in microseconds. It still applies at a zero link rate.'],
    ['overlap', 'Compute / link overlap', 'How much of the shorter interval can overlap: 0 adds both times; 1 keeps the longer time.', 'The viewer subtracts overlap × min(compute-bound time + memory-bound time, communication time) in each phase. Kernel launch overhead is added separately.']
  ]],
  ['Device specifications', [
    ['name', 'Device name', 'Label for a custom device in analysis, shared links and exports.'],
    ['memory_gb', 'Memory (GB)', 'Usable memory per device, in decimal GB. The viewer flags estimates above this limit.', 'Reserve space for the runtime before entering this value if you know its overhead.'],
    ['bandwidth_gbps', 'Bandwidth (GB/s)', 'Peak memory bandwidth of one device, before the utilization adjustment. This is separate from the interconnect.'],
    ['fp16_tflops', 'FP16 (TFLOP/s)', 'Dense half-precision peak per device, in trillions of floating-point operations per second.', 'Use the peak for your accumulation precision. A multiply and add count as two operations.'],
    ['fp8_tflops', 'FP8 (TFLOP/s)', 'Dense FP8 peak per device. Enter zero when unavailable.'],
    ['int8_tops', 'INT8 (TOP/s)', 'Dense INT8 peak in trillions of operations per second. Used as an alternative to FP8. Zero means unavailable.'],
    ['device_link', 'Device link (GB/s)', 'One-way link specification for the device. To include transfer time, set the effective rate under Parallelism.']
  ]],
  ['Latency and throughput', [
    ['latency', 'Latency', 'Estimated elapsed time for the selected stage and batch.', 'Chat latency equals time to first token plus the remaining decode steps multiplied by time per output token. Estimates exclude queuing, other host work and network round trips to the client.'],
    ['ttft', 'First token · TTFT', 'Time to first token: the prefill time for the batch, including the projection to vocabulary logits.'],
    ['tpot', 'Per output token · TPOT', 'Time for one decode step after the first token. In Chat this uses the midpoint context length.', 'A step produces one token per sequence, so its duration is not generally the reciprocal of aggregate throughput.'],
    ['prefill_throughput', 'Prefill (tok/s)', 'Input tokens per second across all sequences, including image tokens. Prefill ends when the first output token is ready.', 'Divide the total input token count by time to first token. The first output token does not count toward the input rate.'],
    ['decode_throughput', 'Decode (tok/s)', 'Output tokens per second after the first token. This estimate excludes prefill and assumes one token per sequence per step.', 'Divide batch size × DP by the time for one step. For a single sequence, this is 1 ÷ TPOT in seconds. A dash means there were no decode steps.'],
    ['throughput', 'End to end (tok/s)', 'All output tokens, including the first, divided by total time across prefill and decode.', 'Chat counts batch size × DP × output tokens. Compare this rate with a benchmark only if its timer also includes prefill.'],
    ['gpus', 'Devices', 'Device ranks in the deployment: TP × PP × DP. EP reuses these ranks.'],
    ['min_gpus', 'Capacity floor', 'A memory-only lower bound for one complete expert group and its pipeline stages.', 'Sum the stage footprints, multiply by TP and the number of attention replicas sharing experts, then divide by device capacity and round up. The result does not guarantee a valid partition.']
  ]],
  ['Memory footprint', [
    ['memory', 'Peak memory', 'Estimated space required per device for weights, scale metadata, cache, temporary activations and communication buffers.', 'Chat uses the largest estimate for each component across phases. The components may peak at different times. Allocator overhead is excluded.'],
    ['capacity', 'Device capacity', 'Memory available on a single device. If the estimate exceeds it, the displayed times assume the workload could fit.'],
    ['weights', 'Resident weights', 'Model parameters stored on this device, including local experts even when the current token does not use them.'],
    ['metadata', 'Metadata', 'Storage for quantization scales, separate from the packed weights.'],
    ['cache', 'Cache & state', 'Persistent key/value tensors, compressed or indexed history and recurrent state.', 'Full attention grows with context. A sliding window caps the retained history. A recurrent layer keeps a fixed-size state.'],
    ['activations', 'Temporary activations', 'Largest modeled workspace for intermediate tensors in a block. This excludes persistent state.'],
    ['buffers', 'Buffers', 'Largest modeled communication buffer on a rank. Consecutive transfers can reuse it.'],
    ['max_batch', 'Max batch', 'Approximate batch limit at the current sequence length and precision.', 'The estimate holds weights and metadata fixed and scales the remaining memory with batch size. Zero means even one sequence does not fit under this assumption.'],
    ['max_context', 'Max context', 'Longest context whose cache fits at this batch size with the current workspace held fixed.', 'The search stops at the configured context limit, or ten million tokens when no limit is listed. Longer prompts can also increase prefill workspace.']
  ]],
  ['Graph and Roofline', [
    ['layer', 'Computation graph', 'Select the full network or open a block to inspect its operators.', 'Nodes follow execution order. A block can run several times with the same weights. Use Full network to return to the selected block. Fit scales the diagram to the available width.'],
    ['operator', 'Node / operator', 'A node represents a block in the network view or one operation inside a block.', 'Arrows show dependencies. A bar compares the operator’s time with the slowest operator in that block.'],
    ['shapes', 'Input, weights and output', 'Shapes of the selected operator’s inputs, weights and output. For example, 1 × 128 × 4096 means one sequence, 128 positions and 4,096 channels.', 'Chat shows prefill shapes but sums work, traffic and latency over the request. A dash means there is no weight tensor to show.'],
    ['ops', 'Work (OP)', 'Estimated arithmetic operations. One multiply-add counts as two operations.', 'Network totals sum one rank’s work from each pipeline stage. Do not multiply by every device to estimate a single request.'],
    ['traffic', 'Traffic (bytes)', 'Cumulative reads and writes. Reading the same weight twice adds traffic without allocating a second copy.', 'Operator rows show link bytes for communication. Block and network traffic totals exclude those link bytes.'],
    ['intensity', 'Arithmetic intensity (OP/byte)', 'Work divided by bytes transferred. On the Roofline plot this is the horizontal axis.'],
    ['performance', 'Performance (OP/s)', 'Operations divided by elapsed seconds. This is the vertical axis on the log-scale Roofline plot.', 'Each point represents a node. Select it to inspect the corresponding block or operator. Link-only operations have no arithmetic throughput.'],
    ['ridge', 'Roofline and ridge point', 'The sloped line is bandwidth × arithmetic intensity. The horizontal line is the adjusted compute rate.', 'Their intersection is the adjusted compute rate divided by adjusted bandwidth. The lower ceiling limits performance. A point can fall below both ceilings when it combines different bottlenecks.'],
    ['bound', 'Bound by', 'For an operator, compare work ÷ compute rate with traffic ÷ bandwidth. The longer time determines the bottleneck.', 'Link marks communication. A block takes the label of its longest time category. A Chat operator that changes bottlenecks takes the label of the phase that contributes more time.']
  ]],
  ['Execution timeline', [
    ['repeat', 'Layer groups and repeats', 'The timeline groups matching blocks. A group marked × 10 contributes ten times the cost of one instance.', 'Select a group to open its first occurrence. The operator table shows one instance. The timeline shows costs before overlap. In Chat, one operator can hit different limits in prefill and decode.'],
    ['compute_time', 'Compute-bound time', 'Time limited by arithmetic throughput, excluding launches and before communication overlap.'],
    ['memory_time', 'Memory-bound time', 'Time limited by device memory bandwidth, excluding launches and before communication overlap.'],
    ['kernel_launch_time', 'Kernel launches', 'Total launch overhead across all local operator calls, including repeated layers and decode steps.', 'Operator times in the graph and table already include this cost. Collectives and pipeline transfers use link startup instead.'],
    ['communication', 'Communication time', 'Total transfer and startup time for collectives and stage boundaries before overlap.', 'The overlap setting can make total latency smaller than the sum of the time categories.']
  ]],
  ['Model and hardware catalogs', [
    ['params', 'Parameters', 'Estimated count of unique model weights. Reusing a layer does not allocate its weights again.', 'The catalog includes supported vision weights. An analysis with image size zero counts the text backbone alone. Checkpoint totals may include additional predictors or encoders.'],
    ['active_params', 'Active parameters', 'Counts shared experts and the routed experts selected for one token along with the rest of the active model.', 'The model counts all resident experts in memory. Different tokens may select different subsets, so active parameters alone do not determine weight traffic.'],
    ['family', 'Family and architecture', 'Family identifies the model series. The tags describe the layer types in its configuration.', 'Full attention reads the context. Window limits history. MLA uses a latent cache. Sparse attention selects or compresses history. Linear and Mamba layers maintain recurrent state. FFN denotes a feed-forward block.'],
    ['hidden', 'Hidden', 'Width of the model’s hidden representation, measured in channels per token.'],
    ['layers', 'Layers', 'Number of decoder block executions, including repeated passes through shared layers.'],
    ['input', 'Input modality', 'Text + image means a vision configuration is available. A nonzero image size includes the vision path.'],
    ['aa', 'AA badge', 'Open-weight model selected from the Artificial Analysis homepage on January 1, 2027.'],
    ['segment', 'Device class', 'Choose Consumer, Server, Workstation or Edge before filtering by vendor or model name.', 'Apple GPU profiles use a specific core count and shared system memory. For a smaller memory budget, use Custom device. An asterisk marks estimated FP16 rates. Switch versions within a series to see each device’s specifications and sources.'],
    ['sources', 'Hardware sources', 'Choose a variant to see the rates for that exact device, then open Sources for the underlying specifications.', 'Memory bandwidth is local to one device. Link rates are one-way and depend on topology. MI250 and MI250X use one logical GPU per die. A dash means no rate is provided.'],
    ['model_size', 'Model size', 'Filter by total parameters, including all experts. B means billion and T means trillion.', 'The four ranges are below 10B, 10B to below 100B, 100B through 1T, and above 1T.'],
    ['vendor', 'Vendor', 'Filter by developer or manufacturer. In a selection dialog, combine a vendor with a name or ID. For an exact memory size, type 32 GB.'],
    ['order', 'Released / Announced', 'Model release or hardware announcement date. Sort within each vendor; select a date to view the source.'],
    ['filter', 'Find models or hardware', 'Search by name, ID, vendor, date or architecture. A dash in a hardware column means the rate is unavailable.']
  ]],
  ['Compare and export', [
    ['axis', 'Vary', 'Choose one input to change. Each run keeps the other settings fixed.'],
    ['values', 'Sweep values', 'Enter up to 16 comma-separated values. Use positive integers for counts and the supported widths for precision.'],
    ['devices', 'Devices to compare', 'Select up to 16 devices across vendors and classes. Choose Apply selection, then Run sweep. Closing the dialog cancels unconfirmed changes.'],
    ['metric', 'Chart metric', 'Compare prefill, decode or end-to-end rates, timing or peak memory. Select a run to inspect it.', 'A dash means the run did not include that phase. Only Chat reports an end-to-end rate.'],
    ['saved', 'Saved runs', 'Save up to eight configurations and their estimates for comparison. Reloading the page clears the list.'],
    ['share', 'Share', 'Copy the current settings into a link. Recipients can read custom hardware values. Saved comparisons are not included.'],
    ['export', 'Export', 'CSV contains settings and totals. JSON preserves custom device specifications and includes operator details for single analyses.', 'Raw durations use seconds and sizes use bytes. Display units are decimal: 1 GB is one billion bytes.']
  ]]
]

export const terms = new Map(sections.flatMap(([, rows]) =>
  rows.map(([key, title, hint, detail]) => [key, {title, hint, detail}])))
