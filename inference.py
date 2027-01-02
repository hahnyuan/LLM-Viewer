"""Combine rank-local operator traces into a whole-model inference estimate."""
from collections import Counter
from functools import lru_cache
from math import ceil, sqrt

from catalog import MODELS
from devices import ALIASES, DEVICES, resolve
from operators import Trace, shape
from parallelism import plan


# Packed widths describe storage and traffic; the hardware profile supplies peak rates.
BIT_WIDTHS = (16, 8, 6, 5, 4, 3, 2, 1.58, 1)

DEFAULTS = dict(stage="chat", prompt=2048, output=128, batch=1, flash=True,
                tp=1, ep=1, pp=1, dp=1, image_size=0, w_bits=16, a_bits=16,
                kv_bits=16, kernel_launch_us=1.0, link_gbps=0, link_us=0, compute_efficiency=1,
                bandwidth_efficiency=1, overlap=0)


def settings(request, model):
    hardware = resolve(request.get("hardware", "nvidia_H100_SXM"))
    s = {k: request.get(k, v) for k, v in DEFAULTS.items()}
    limits = dict(prompt=10_000_000, output=65536, batch=65536,
                  tp=1024, ep=1024, pp=len(model["layers"]), dp=1024, image_size=4096)
    for k, high in limits.items():
        if type(s[k]) is not int or not int(k != "image_size") <= s[k] <= high:
            raise ValueError(f"Check {k}: expected an integer from {int(k != 'image_size')} to {high}")
    ranges = {"kernel_launch_us": (0, 1e7), "link_gbps": (0, 1e7), "link_us": (0, 1e7),
              "compute_efficiency": (1e-6, 1), "bandwidth_efficiency": (1e-6, 1),
              "overlap": (0, 1)}
    for k, (low, high) in ranges.items():
        value = s[k]
        if (type(value) not in (int, float) or not low <= value <= high
                or (k != "kernel_launch_us" and 0 < value < 1e-6)):
            raise ValueError(f"Check {k}: expected a value from {low} to {high}")
    if s["stage"] not in ("prefill", "decode", "chat") or type(s["flash"]) is not bool:
        raise ValueError("Check stage and flash settings")
    for k in ("w_bits", "a_bits", "kv_bits"):
        if type(s[k]) not in (int, float) or s[k] not in BIT_WIDTHS:
            raise ValueError(f"{k} must be one of: {', '.join(map(str, BIT_WIDTHS))}")
    if s["image_size"] and not model.get("vision"):
        raise ValueError("This model has no vision encoder")
    s["layout"] = plan(s, model["layers"])
    low_precision = max(s["w_bits"], s["a_bits"]) <= 8
    fast = hardware.get("fp8_tflops") or hardware.get("int8_tops")
    rate = fast if low_precision and fast else hardware["fp16_tflops"]
    s.update(peak=rate * 1e12 * s["compute_efficiency"],
             bandwidth=hardware["bandwidth_gbps"] * 1e9 * s["bandwidth_efficiency"],
             capacity=hardware["memory_gb"] * 1e9, unified=hardware.get("unified", False),
             fp16_kind=hardware.get("fp16_kind", ""))
    return s


def groups(model):
    """Group identical costs, keeping both logical depth and unique weights."""
    grouped = {}
    for i, layer in enumerate(model["layers"]):
        spec = tuple(sorted((k, v) for k, v in layer.items() if k != "weight_group"))
        if spec not in grouped:
            grouped[spec] = (layer, [], set())
        _, positions, weights = grouped[spec]
        positions.append(i + 1)
        weights.add(layer.get("weight_group", i))
    return grouped.values()


def stages(model, s, tokens, context, prefill):
    h = model["hidden"]
    batch = s["batch"]
    if s["image_size"]:
        vision = model["vision"]
        width = vision["hidden"]
        patches = ceil(s["image_size"] / vision["patch"]) ** 2
        patch = Trace(s, batch, patches, width)
        patch.linear("Patches", vision["patch"] ** 2 * vision["channels"], width)
        yield "Patch embedding", "vision", 1, 1, patch
        encoder = Trace(dict(s, tp=1), batch, patches, width)
        encoder.block(dict(kind="full", heads=vision["heads"], kv_heads=vision["heads"],
                           ffn=vision["ffn"], head_dim=vision["head_dim"], gated=False), patches)
        encoder.cache = 0
        yield "Vision encoder", "vision", vision["layers"], vision["layers"], encoder
        merge = vision["merge"]
        project = Trace(s, batch, ceil(sqrt(patches) / merge) ** 2, width)
        project.linear("Project image", width * merge ** 2, h)
        yield "Image projection", "vision", 1, 1, project

    embed = Trace(s, batch, tokens, h)
    embed.params = embed.active = h * model["vocab"]
    embed.local = embed.params / s["tp"]
    embed.add("Embedding", 0, embed.n * h * (embed.a + embed.w),
              shape(batch, tokens), embed.tensor(h), shape(model["vocab"], h))
    yield "Token embedding", "embedding", 1, 1, embed

    for layer, positions, weights in groups(model):
        block = Trace(s, batch, tokens, h).block(layer, context)
        name = (layer["kind"].upper() if layer["kind"] in ("mla", "ffn") else layer["kind"].title()) + (" · MoE" if layer.get("experts") else "")
        block.positions = positions
        yield f"{positions[0]} · {name}", layer["kind"], len(positions), len(weights), block

    final = Trace(s, batch, 1, h)
    # Display all stage-boundary transfers before the output head, without a false logits dependency.
    if s["pp"] > 1:
        data = shape(batch, tokens, h)
        final.add("Pipeline transfer", 0, batch * tokens * h * final.a, data, data, link=True)
        for field in ("seconds", "bytes"):
            final.ops[-1][field] *= s["pp"] - 1
    final.norm("Final norm")
    final.linear("LM head", h, ceil(model["vocab"] / s["tp"]), s["tp"])
    if model["tied"]:
        final.params = final.active = h
        if s["pp"] == 1:
            final.local = h
    yield "Output", "output", 1, 1, final


def placement(model, layout, trace, kind, repeats=1):
    """Yield stage index, executions and distinct weights on that stage."""
    if kind == "output":
        yield layout.pp - 1, 1, 1
    elif kind in ("embedding", "vision"):
        yield 0, repeats, repeats
    else:
        stages = {}
        for pos in trace.positions:
            bucket = stages.setdefault(layout.stage(pos), [])
            bucket.append(model["layers"][pos - 1].get("weight_group", pos - 1))
        for stage, weights in stages.items():
            yield stage, len(weights), len(set(weights))


def evaluate(model, s, tokens, context, prefill):
    aggregate = Counter()
    launch = s["kernel_launch_us"] * 1e-6
    layers = []
    layout = s["layout"]
    memory = [Counter(weights=0, activations=0, buffers=0, cache=0) for _ in range(layout.pp)]
    for name, kind, count, unique, trace in stages(model, s, tokens, context, prefill):
        aggregate["params"] += trace.params * unique
        inactive = kind == "vision" and not prefill
        for stage, runs, copies in placement(model, layout, trace, kind, count):
            rank = memory[stage]
            rank["weights"] += trace.local * trace.w * copies
            if not inactive:
                rank["cache"] += trace.cache * runs
                rank["activations"] = max(rank["activations"], trace.scratch)
                rank["buffers"] = max(rank["buffers"], trace.buffers)
        if inactive:
            continue
        aggregate["active_params"] += trace.active * unique
        for op in trace.ops:
            aggregate["ops"] += op["flops"] * count
            if op["bound"] == "communication":
                aggregate["communication"] += op["seconds"] * count
                continue
            aggregate["traffic"] += op["bytes"] * count
            aggregate[op["bound"] + "_time"] += op["seconds"] * count
            # One launch per local operator call, independent of batch size.
            # Keep it separate in the summary but include it in the trace.
            aggregate["kernel_launches"] += count
            op["seconds"] += launch
        layers.append(dict(name=name, kind=kind, count=count, ops=trace.ops,
                           positions=getattr(trace, "positions", [])))
    for rank in memory:
        rank["metadata"] = rank["weights"] / trace.w * 2 / 128 if s["w_bits"] < 16 else 0
        if layout.pp > 1:
            # A stage receives or sends one hidden-state tensor at each boundary.
            transfer = s["batch"] * tokens * model["hidden"] * trace.a
            rank["buffers"] = max(rank["buffers"], transfer)
    busy = aggregate["compute_time"] + aggregate["memory_time"]
    comm = aggregate["communication"]
    aggregate["kernel_launch_time"] = aggregate["kernel_launches"] * launch
    aggregate["latency"] = busy + comm - s["overlap"] * min(busy, comm) + aggregate["kernel_launch_time"]
    for key in ("compute_time", "memory_time", "communication"):
        aggregate.setdefault(key, 0)
    return aggregate, layers, memory


def join_layers(first, decode, steps):
    # Prefill may also contain vision layers. Layer names are unique within a trace.
    by_name = {group["name"]: group for group in decode}
    for group in first:
        other = by_name.get(group["name"])
        if other is None:
            continue
        for op, step in zip(group["ops"], other["ops"], strict=True):
            for key in ("flops", "seconds", "bytes"):
                op[key] += steps * step[key]
            if op["bound"] != step["bound"]:
                if op["seconds"] < 2 * steps * step["seconds"]:
                    op["bound"] = step["bound"]
    return first


def cache_limit(model, s, spare):
    """Search cache capacity at fixed workspace, including recurrent and windowed layers."""
    if min(spare) <= 0:
        return 0
    specs = [(layer, Counter(s["layout"].stage(p) for p in positions))
             for layer, positions, _ in groups(model)]
    low, high = 0, model["context"] or 10_000_000
    while low < high:
        size = (low + high + 1) // 2
        required = Counter()
        for layer, per_stage in specs:
            block = Trace(s, s["batch"], 1, model["hidden"])
            if layer["kind"] in ("linear", "mamba"):
                block.recurrent(layer)
            elif layer["kind"] != "ffn":
                block.attention(layer, size)
            for stage, count in per_stage.items():
                required[stage] += count * block.cache
        if all(required[i] <= space for i, space in enumerate(spare)):
            low = size
        else:
            high = size - 1
    return low


def analyze(request, model=None):
    if not isinstance(request, dict):
        raise ValueError("Expected a JSON object")
    if model is None:
        model = MODELS.get(str(request.get("model")))
    if model is None:
        raise ValueError("Select a supported model")
    s = settings(request, model)
    stage = s["stage"]
    batch = s["batch"]
    prompt = s["prompt"]
    if s["image_size"]:
        vision = model["vision"]
        prompt += ceil(s["image_size"] / (vision["patch"] * vision["merge"])) ** 2
    steps = s["output"] - 1 if stage == "chat" else 0
    pre, first, pre_memory = evaluate(model, s, prompt, prompt, True)
    # Estimate long generation work at the mean decode length; memory at the end.
    midpoint = prompt + ((steps + 1) // 2 if steps else 0)
    dec, last, dec_memory = evaluate(model, s, 1, midpoint, False)
    end_memory = dec_memory
    if steps > 1:
        _, _, end_memory = evaluate(model, s, 1, prompt + steps, False)

    if stage == "decode":
        total, layers = dec.copy(), last
    else:
        total, layers = pre.copy(), first
        if steps:
            for key in ("ops", "traffic", "compute_time", "memory_time", "latency", "communication",
                        "kernel_launches", "kernel_launch_time"):
                total[key] += steps * dec[key]
            layers = join_layers(first, last, steps)
    layout = s["layout"]
    capacity = s["capacity"]
    footprints = dec_memory if stage == "decode" else pre_memory
    if steps:
        for rank, final in zip(footprints, end_memory, strict=True):
            for key in ("buffers", "activations", "cache"):
                rank[key] = max(rank[key], final[key])
    spare, batches = [], []
    for rank in footprints:
        fixed = rank["weights"] + rank["metadata"]
        scratch = rank["activations"] + rank["buffers"]
        variable = scratch + rank["cache"]
        rank["memory"] = fixed + variable
        spare.append(capacity - fixed - scratch)
        if variable:
            batches.append(int(max(0, capacity - fixed) * batch / variable))
        elif fixed > capacity:
            batches.append(0)
    peak = max(range(layout.pp), key=lambda i: footprints[i]["memory"])
    total = {**total, **footprints[peak]}
    max_context = cache_limit(model, s, spare)
    max_batch = min(batches, default=0)
    # A self-contained copy needs every attention group sharing its routed experts.
    aggregate_bytes = sum(rank["memory"] for rank in footprints) * layout.tp * layout.joined_replicas
    sequences = batch * s["dp"]
    served = prompt if stage == "prefill" else steps + 1
    # TTFT and TPOT remain available for standalone estimates. The phase
    # fields describe only work that contributes to this request.
    decode_steps = 1 if stage == "decode" else steps
    prefill_latency = pre["latency"] if stage != "decode" else 0
    total.update(capacity=capacity, peak_stage=peak + 1, max_batch=max_batch,
                 max_context=max_context, min_gpus=ceil(aggregate_bytes / capacity),
                 gpus=layout.devices, expert_tp=layout.expert_tp, expert_dp=layout.expert_dp,
                 ttft=pre["latency"], tpot=dec["latency"],
                 prefill_latency=prefill_latency, decode_latency=decode_steps * dec["latency"],
                 decode_steps=decode_steps,
                 prefill_throughput=sequences * prompt / prefill_latency if prefill_latency else None,
                 decode_throughput=sequences / dec["latency"] if decode_steps else None,
                 throughput=sequences * served / total["latency"])
    warnings = []
    if s["unified"]:
        warnings.append("Unified memory is shared with the OS and apps. The estimate uses the full preset capacity.")
    if s["fp16_kind"] == "estimated vector":
        warnings.append("The FP16 rate estimates GPU vector throughput, excluding the Neural Engine.")
    if total["memory"] > capacity:
        warnings.append("Estimated memory exceeds device capacity. Timing assumes the model fits.")
    if model["context"] and prompt + steps > model["context"]:
        warnings.append("Sequence exceeds the configured context window.")
    if max(s["tp"], s["ep"], s["pp"]) > 1 and not s["link_gbps"]:
        warnings.append("Set a link rate to include transfer time.")
    if s["pp"] > 1:
        warnings.append("Pipeline stages use contiguous layers. Latency follows one batch without interleaving.")
    return dict(summary=total, layers=layers, warnings=warnings, pipeline=footprints,
                peak_ops=s["peak"], bandwidth=s["bandwidth"])


@lru_cache(maxsize=1)
def catalog():
    models = []
    for model in MODELS.values():
        s = settings({}, model)
        if model.get("vision"):
            s["image_size"] = 224
        total, _, _ = evaluate(model, s, 1, 1, False)
        models.append(dict(id=model["id"], name=model["name"], family=model["family"],
                           vendor=model["vendor"], released=model["released"],
                           release_source=model.get("release_source", model["source"]),
                           source=model["source"], aa=bool(model.get("aa")), hidden=model["hidden"],
                           vocab=model["vocab"], layers=len(model["layers"]),
                           context=model["context"], kinds=sorted({x["kind"] for x in model["layers"]}),
                           vision=bool(model.get("vision")), params=total["params"],
                           active_params=total["active_params"]))
    return dict(models=models, hardware=list(DEVICES.values()), hardware_aliases=ALIASES,
                bit_widths=list(BIT_WIDTHS))
