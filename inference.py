"""Combine rank-local operator traces into a whole-model inference estimate."""
from collections import Counter
from functools import lru_cache
from math import ceil, sqrt

from catalog import MODELS
from devices import ALIASES, DEVICES, resolve
from operators import Trace, shape


# Packed widths describe storage and traffic; the hardware profile supplies peak rates.
BIT_WIDTHS = (16, 8, 6, 5, 4, 3, 2, 1.58, 1)

DEFAULTS = dict(stage="chat", prompt=2048, output=128, batch=1, flash=True,
                tp=1, ep=1, pp=1, dp=1, image_size=0, w_bits=16, a_bits=16,
                kv_bits=16, link_gbps=0, link_us=0, compute_efficiency=1,
                bandwidth_efficiency=1, overlap=0)


def settings(request, model):
    hardware = resolve(request.get("hardware", "nvidia_H100_SXM"))
    s = {k: request.get(k, v) for k, v in DEFAULTS.items()}
    limits = dict(prompt=10_000_000, output=65536, batch=65536,
                  tp=1024, ep=1024, pp=len(model["layers"]), dp=1024, image_size=4096)
    for k, high in limits.items():
        if type(s[k]) is not int or not int(k != "image_size") <= s[k] <= high:
            raise ValueError(f"Check {k}: expected an integer from {int(k != 'image_size')} to {high}")
    for k in ("link_gbps", "link_us", "compute_efficiency", "bandwidth_efficiency", "overlap"):
        value = s[k]
        low, high = (0, 1e7) if k.startswith("link") else (0 if k == "overlap" else 1e-6, 1)
        if type(value) not in (int, float) or not low <= value <= high or 0 < value < 1e-6:
            raise ValueError(f"Check {k}: expected a value from {low} to {high}")
    if s["stage"] not in ("prefill", "decode", "chat") or type(s["flash"]) is not bool:
        raise ValueError("Check stage and flash settings")
    for k in ("w_bits", "a_bits", "kv_bits"):
        if type(s[k]) not in (int, float) or s[k] not in BIT_WIDTHS:
            raise ValueError(f"{k} must be one of: {', '.join(map(str, BIT_WIDTHS))}")
    tp = s["tp"]
    if s["image_size"] and not model.get("vision"):
        raise ValueError("This model has no vision encoder")
    if s["ep"] > 1 and not any(x.get("experts") for x in model["layers"]):
        raise ValueError("Expert parallelism requires a mixture-of-experts model")
    for x in model["layers"]:
        if x.get("experts", 0) % s["ep"]:
            raise ValueError("EP must divide the number of experts")
        heads = x.get("linear_heads", x["heads"])
        keys = x.get("linear_key_heads", x["kv_heads"])
        if heads % tp or x["ffn"] % tp or x.get("o_groups", tp) % tp:
            raise ValueError("TP must divide attention heads, output groups and FFN width")
        if max(keys, tp) % min(keys, tp):
            raise ValueError("KV heads cannot be divided or replicated evenly across TP ranks")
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
    final.norm("Final norm")
    final.linear("LM head", h, ceil(model["vocab"] / s["tp"]), s["tp"])
    if model["tied"]:
        final.params = final.active = h
        if s["pp"] == 1:
            final.local = h
    if s["pp"] > 1:
        data = shape(batch, tokens, h)
        final.add("Pipeline transfer", 0, batch * tokens * h * final.a, data, data, link=True)
        for field in ("seconds", "bytes"):
            final.ops[-1][field] *= s["pp"] - 1
    yield "Output", "output", 1, 1, final


def evaluate(model, s, tokens, context, prefill):
    aggregate = Counter()
    layers = []
    for name, kind, count, unique, trace in stages(model, s, tokens, context, prefill):
        aggregate["params"] += trace.params * unique
        aggregate["weights"] += trace.local * trace.w * unique
        if kind == "vision" and not prefill:
            continue
        aggregate["active_params"] += trace.active * unique
        aggregate["cache"] += trace.cache * count
        aggregate["activations"] = max(aggregate["activations"], trace.scratch)
        aggregate["buffers"] = max(aggregate["buffers"], trace.buffers)
        for op in trace.ops:
            comm = op["bound"] == "communication"
            if not comm:
                aggregate["traffic"] += op["bytes"] * count
            aggregate["ops"] += op["flops"] * count
            key = "communication" if comm else op["bound"] + "_time"
            aggregate[key] += op["seconds"] * count
        layers.append(dict(name=name, kind=kind, count=count, ops=trace.ops,
                           positions=getattr(trace, "positions", [])))
    aggregate["weights"] /= s["pp"]
    aggregate["cache"] /= s["pp"]
    aggregate["metadata"] = (aggregate["weights"] / trace.w * 2 / 128
                             if s["w_bits"] < 16 else 0)
    busy = aggregate["compute_time"] + aggregate["memory_time"]
    comm = aggregate["communication"]
    aggregate["latency"] = busy + comm - s["overlap"] * min(busy, comm)
    for key in ("compute_time", "memory_time", "communication"):
        aggregate.setdefault(key, 0)
    return aggregate, layers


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
    if spare <= 0:
        return 0
    specs = list(groups(model))
    low, high = 0, model["context"] or 10_000_000
    while low < high:
        size = (low + high + 1) // 2
        required = 0
        for layer, positions, _ in specs:
            block = Trace(s, s["batch"], 1, model["hidden"])
            if layer["kind"] in ("linear", "mamba"):
                block.recurrent(layer)
            elif layer["kind"] != "ffn":
                block.attention(layer, size)
            required += len(positions) * block.cache
        if required <= spare * s["pp"]:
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
    pre, first = evaluate(model, s, prompt, prompt, True)
    # Estimate long generation work at the mean decode length; memory at the end.
    midpoint = prompt + ((steps + 1) // 2 if steps else 0)
    dec, last = evaluate(model, s, 1, midpoint, False)
    end = dec
    if steps > 1:
        end, _ = evaluate(model, s, 1, prompt + steps, False)

    if stage == "decode":
        total, layers = dec.copy(), last
    else:
        total, layers = pre.copy(), first
        if steps:
            for key in ("ops", "traffic", "compute_time", "memory_time", "latency", "communication"):
                total[key] += steps * dec[key]
            layers = join_layers(first, last, steps)
            for key in ("buffers", "activations", "cache"):
                total[key] = max(total[key], end[key])

    gpus = s["tp"] * s["ep"] * s["pp"]
    fixed = total["weights"] + total["metadata"]
    variable = total["cache"] + total["buffers"] + total["activations"]
    capacity = s["capacity"]
    # Capacity bounds assume balanced placement and no allocator overhead.
    spare = capacity - fixed - total["activations"] - total["buffers"]
    max_context = cache_limit(model, s, spare)
    if stage == "prefill":
        served = prompt
    else:
        served = steps + 1
    total.update(memory=fixed + variable, capacity=capacity,
                 ttft=pre["latency"], tpot=dec["latency"],
                 throughput=batch * s["dp"] * served / total["latency"],
                 gpus=gpus * s["dp"], max_batch=int(max(0, capacity - fixed) * batch / variable),
                 max_context=max_context, min_gpus=ceil((fixed + variable) * gpus / capacity))
    warnings = []
    if s["unified"]:
        warnings.append("Unified memory is shared with the OS and apps. The estimate uses the full preset capacity.")
    if s["fp16_kind"] == "estimated vector":
        warnings.append("The FP16 rate estimates GPU vector throughput, excluding the Neural Engine.")
    if total["memory"] > capacity:
        warnings.append("Estimated memory exceeds device capacity. Timing assumes the model fits.")
    if model["context"] and prompt + steps > model["context"]:
        warnings.append("Sequence exceeds the configured context window.")
    if gpus > 1 and not s["link_gbps"]:
        warnings.append("Set a link rate to include transfer time.")
    if s["pp"] > 1:
        warnings.append("Pipeline capacity assumes balanced stages and no scheduling bubbles.")
    return dict(summary=dict(total), layers=layers, warnings=warnings,
                peak_ops=s["peak"], bandwidth=s["bandwidth"])


@lru_cache(maxsize=1)
def catalog():
    models = []
    for model in MODELS.values():
        s = settings({}, model)
        if model.get("vision"):
            s["image_size"] = 224
        total, _ = evaluate(model, s, 1, 1, False)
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
