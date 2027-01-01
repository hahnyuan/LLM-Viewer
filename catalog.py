"""Offline inference shapes. Presets contain the relevant fields from each source config."""
import json
from pathlib import Path


def _first(config, *keys, default=None):
    return next((config[k] for k in keys if config.get(k) is not None), default)


def _positive(value, field):
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected a positive integer for {field}")
    return value


def _vision(raw):
    v = _first(raw, "vision_config", "vision_encoder")
    if not isinstance(v, dict):
        raise ValueError("Expected a vision configuration object")
    width = _positive(_first(v, "hidden_size", "vt_hidden_size"), "vision hidden_size")
    heads = _positive(_first(v, "num_attention_heads", "num_heads", "vt_num_attention_heads"),
                      "vision heads")
    ratio = v.get("pixel_shuffle_ratio", v.get("downsample_ratio", raw.get("downsample_ratio", 1)))
    merge = _first(v, "spatial_merge_size", "adapter_merge_size", "merge_size")
    if merge is None:
        if "merge_kernel_size" in v:
            merge = v["merge_kernel_size"][0]
        elif raw.get("model_type") == "gemma3":
            merge = 4  # 64 × 64 SigLIP patches pooled to 16 × 16 image tokens
        else:
            merge = int(1 / ratio) if ratio < 1 else ratio
    ffn = _first(v, "intermediate_size", "vt_intermediate_size")
    ratio = v.get("mlp_ratio", 4)
    if type(ratio) not in (int, float) or not 0 < ratio <= 1024:
        raise ValueError("Invalid vision MLP expansion ratio")
    return dict(hidden=width, heads=heads,
                layers=_first(v, "num_hidden_layers", "depth", "vt_num_hidden_layers"),
                head_dim=v.get("head_dim", v.get("qkv_hidden_size", width) // heads),
                ffn=ffn or int(width * ratio),
                patch=_first(v, "patch_size", "native_patch_size"), merge=merge,
                channels=_first(v, "num_channels", "in_channels", "in_chans", default=3))


def _feed_forward(t, i, block):
    if block in ("attention", "mamba", "M", "*"):
        return dict(attention_only=True, ffn=0)
    moe = t.get("moe") or t
    dense = _first(t, "first_dense_intermediate_size", "intermediate_size_mlp", "intermediate_size",
                   "ffn_dim", "ffn_hidden_size", "hidden_dim", "n_inner")
    if dense is None and "n_embd" in t:
        dense = 4 * t["n_embd"]
    gated = (t.get("model_type") not in ("opt", "gptj", "ergo") and
             t.get("mlp_hidden_act") != "relu2" and t.get("ffn_type") != "squared_relu")
    experts = _first(moe, "num_experts", "n_routed_experts", "num_local_experts", default=0)
    if not experts or block == "-":
        return dict(ffn=dense, gated=gated)
    if t.get("moe_layers") is not None:
        route = i in t["moe_layers"]
    elif t.get("mlp_layer_types") is not None:
        route = t["mlp_layer_types"][i] in ("sparse", "moe")
    else:
        start = _first(t, "first_k_dense_replace", "num_dense_blocks", default=0)
        step = _first(t, "decoder_sparse_step", "interleave_moe_layer_step", default=1)
        route = (i >= start and i not in (t.get("mlp_only_layers") or []) and
                 (i + 1) % step == 0 and i % t.get("moe_layer_freq", 1) == 0)
    if not route:
        return dict(ffn=dense, gated=gated)
    ffn = _first(moe, "moe_intermediate_size", "expert_hidden_dim", "intermediate_size")
    k = _first(moe, "num_experts_per_tok", "num_experts_per_token", "experts_per_token")
    shared = _first(moe, "n_shared_experts", "num_shared_experts", default=0)
    if t.get("model_type") == "llama4_text":
        shared = 1
    _positive(ffn, "expert FFN width")
    if type(shared) is not int or shared < 0:
        raise ValueError("Invalid shared expert count")
    shared_width = _first(moe, "moe_shared_expert_intermediate_size", "shared_intermediate_size",
                          "shared_expert_intermediate_size", default=shared * ffn)
    result = dict(ffn=ffn, gated=gated, experts=experts, top_k=k,
                  shared=shared or int(bool(shared_width)), shared_ffn=shared_width)
    latent = _first(moe, "expert_latent_dim", "moe_latent_size", "routed_expert_hidden_size")
    if latent:
        result["expert_hidden"] = latent
    return result


def _is_linear(t, i, layer_type):
    if layer_type == "linear_attention":
        return True
    if "layer_group_size" in t:
        return bool(t["layer_group_size"][i])  # Ling: seven KDA followed by one CSA
    if t.get("linear_attn_config"):
        return i + 1 in t["linear_attn_config"]["kda_layers"]  # Kimi uses one-based IDs
    if t.get("full_attention_interval") and "layer_types" not in t:
        return (i + 1) % t["full_attention_interval"] != 0
    return False


def _window(t, i, layer_type):
    if layer_type == "full_attention" or t.get("use_sliding_window") is False:
        return None
    if t.get("local_layer_ids") is not None:
        return t["sliding_window_size"] if i in t["local_layer_ids"] else None
    if t.get("no_rope_layers") is not None:
        return t.get("attention_chunk_size") if t["no_rope_layers"][i] else None
    interval = _first(t, "global_attention_every_n_layers", "sliding_window_pattern")
    if t.get("model_type") == "gemma2":
        interval = 2
    if interval and (i + 1) % interval == 0:
        return None
    return _first(t, "sliding_window", "local_attention_window")


def _attention(t, i, block, heads, kv, head_dim):
    common = dict(heads=heads, kv_heads=kv, head_dim=head_dim)
    layer_type = t["layer_types"][i] if t.get("layer_types") is not None else None
    if layer_type not in (None, "full_attention", "sliding_attention", "linear_attention", "indexed_attention"):
        raise ValueError(f"Unsupported attention type: {layer_type}")
    if block in ("moe", "-", "E"):
        return dict(kind="ffn", **common)
    if block == "mamba":
        return dict(kind="mamba", **common, state_dim=t["ssm_state_size"], conv=t["conv_kernel"],
                    linear_heads=t["mamba_num_heads"], key_dim=t["mamba_head_dim"],
                    value_dim=t["mamba_head_dim"], linear_key_heads=t["n_groups"])
    if block == "M" or _is_linear(t, i, layer_type):
        linear = _first(t, "gdp", "linear_attn_config", default=t)
        dim = linear.get("head_dim", head_dim)
        count = linear.get("num_heads", heads)
        # Ling's qk_head_dim describes the separate sparse path, not KDA.
        kdim = linear["qk_head_dim"] if "gdp" in t else linear.get("linear_key_head_dim", dim)
        common["head_dim"] = kdim
        return dict(kind="linear", **common,
                    linear_heads=_first(linear, "n_v_heads", "linear_num_value_heads", default=count),
                    linear_key_heads=_first(linear, "n_qk_heads", "linear_num_key_heads", default=count),
                    key_dim=kdim,
                    value_dim=_first(linear, "v_head_dim", "linear_value_head_dim", default=dim),
                    conv=_first(linear, "conv_kernel_size", "linear_conv_kernel_dim",
                                "short_conv_kernel_size", default=4))

    kind = "full"
    if t.get("kv_lora_rank"):
        kind = "mla"
        rope = t.get("qk_rope_head_dim", 0)
        common.update(kv_rank=t["kv_lora_rank"], q_rank=t.get("q_lora_rank") or 0,
                      rope_dim=rope, v_dim=t.get("v_head_dim", head_dim),
                      head_dim=t["qk_nope_head_dim"] + rope)
    window = _window(t, i, layer_type)
    if window:
        common["window"] = window
        kind = "window"

    index = _first(t, "dsa", "dsa_config", default=t)
    topk = _first(index, "index_topk", "indexer_budget")
    if t.get("dsa"):
        topk = index["topk"]
    if t.get("compress_ratios") is not None:
        # V4 has window-only layers followed by a mix of compressed caches.
        common.update(compression=t["compress_ratios"][i], q_rank=t["q_lora_rank"],
                      o_rank=t["o_lora_rank"], o_groups=t["o_groups"])
        if not common["compression"]:
            topk = None
        elif common["compression"] == 128:
            # Highly compressed attention uses all compressed entries (no indexer).
            kind = "sparse"
            topk = None
        if "kv_source_layer_ids" in t and common["compression"]:
            common["kv_shared"] = i not in t["kv_source_layer_ids"]
        if "index_source_layer_ids" in t:
            common["index_shared"] = i not in t["index_source_layer_ids"]
    if topk:
        kind = "sparse"
        common.update(index_topk=topk,
                      index_heads=_first(index, "index_n_heads", "index_num_heads", "indexer_n_heads", "n_heads"),
                      index_dim=_first(index, "index_head_dim", "indexer_head_dim", "head_dim"))
        if t.get("indexer_types") is not None:
            common["index_shared"] = t["indexer_types"][i] == "shared"
        if t.get("compress_ratios") is None:
            common["compression"] = _first(index, "index_compress_ratio", "indexer_compress_ratio", default=1)
    if layer_type == "sliding_attention" and not window:
        raise ValueError("Sliding attention needs a window size")
    if layer_type == "indexed_attention" and not topk:
        raise ValueError("Indexed attention needs an index budget")
    return dict(kind=kind, **common)


def _layers(t, width):
    count = _positive(_first(t, "num_hidden_layers", "n_layer", "n_layers", "num_layers",
                             default=len(t.get("layers_block_type", []))), "layer count")
    if count > 1024:
        raise ValueError("At most 1024 blocks are supported")
    heads = _positive(_first(t, "num_attention_heads", "n_head", "n_heads"), "attention heads")
    kv = _positive(_first(t, "num_key_value_heads", "multi_query_group_num", "n_kv_heads",
                          default=heads), "KV heads")
    if heads % kv:
        raise ValueError("Query head count must be divisible by KV head count")
    if not t.get("head_dim") and width % heads and not t.get("kv_lora_rank"):
        raise ValueError("Specify head_dim when hidden_size is not divisible by num_attention_heads")
    dim = _positive(_first(t, "head_dim", default=width // heads), "head_dim")
    for key in ("layer_types", "mlp_layer_types", "layer_group_size", "no_rope_layers"):
        if t.get(key) is not None and len(t[key]) != count:
            raise ValueError(f"{key} length does not match layer count")
    blocks = _first(t, "layers_block_type", "hybrid_layer_pattern", default=[None] * count)
    if len(blocks) != count:
        raise ValueError("Block count does not match layer count")
    layers = []
    for i, block in enumerate(blocks):
        if block not in (None, "attention", "mamba", "moe", "M", "E", "*", "-"):
            raise ValueError(f"Unsupported block type: {block}")
        layer = _attention(t, i, block, heads, kv, dim)
        layer.update(_feed_forward(t, i, block))
        for key, value in layer.items():
            if key in ("kind", "attention_only", "gated", "kv_shared", "index_shared"):
                continue
            if key == "ffn" and layer.get("attention_only"):
                continue
            if key in ("shared", "shared_ffn", "compression", "q_rank", "rope_dim") and type(value) is int and value == 0:
                continue
            _positive(value, key)
        if layer.get("top_k", 0) > layer.get("experts", 0):
            raise ValueError("More active than available experts")
        layers.append(layer)
    # Each repeated execution has its own activations, but references the same weights.
    if t.get("loop_layers"):
        start, size, cycles = t["loop_prelude_layers"], t["loop_layers"], t["loop_cycles"]
        if not (0 <= start < start + size <= count and 1 <= cycles and count + (cycles - 1) * size <= 1024):
            raise ValueError("Invalid loop bounds")
        for i in range(start, start + size):
            layers[i]["weight_group"] = i
        layers[start:start + size] = [layer.copy() for _ in range(cycles) for layer in layers[start:start + size]]
    return layers


def parse_config(raw: dict) -> dict:
    """Read HF config.json or Mistral params.json data without loading model code."""
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON object")
    t = _first(raw, "text_config", "llm_config", default=raw)
    if not isinstance(t, dict):
        raise ValueError("Expected a text configuration object")
    if raw.get("model_type") == "llava" and t.get("model_type") == "llama":
        # HF omits defaults from nested LlamaConfig in early LLaVA checkpoints.
        t = dict({"hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32,
                  "intermediate_size": 11008}, **t)
    family = raw.get("model_type") or t.get("model_type") or "custom"
    tied = t.get("model_type") in ("gemma2", "gemma3_text", "opt")
    width = _positive(_first(t, "hidden_size", "n_embd", "dim"), "hidden_size")
    try:
        model = dict(id="local", name="Local model", family=family, source="",
                     hidden=width, vocab=_positive(_first(t, "vocab_size", "padded_vocab_size"), "vocabulary"),
                     tied=_first(t, "tie_word_embeddings", "tied_embeddings",
                                 default=raw.get("tie_word_embeddings", tied)),
                     context=_first(t, "max_position_embeddings", "n_positions", "seq_length",
                                    "model_max_length", default=0),
                     layers=_layers(t, width))
        if not isinstance(model["family"], str) or type(model["tied"]) is not bool:
            raise ValueError("Expected model_type as a string and tie_word_embeddings as a boolean")
        if model["context"] != 0:
            _positive(model["context"], "context length")
        if raw.get("vision_config") or raw.get("vision_encoder"):
            model["vision"] = _vision(raw)
            for key, value in model["vision"].items():
                _positive(value, "vision " + key)
        return model
    except (KeyError, IndexError, TypeError, ZeroDivisionError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Invalid or incomplete model configuration: {exc}") from exc


def _catalog():
    models = {}
    for entry in json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8")):
        raw = entry.pop("config")
        models[entry["id"]] = {**parse_config(raw), **entry}
    return models


MODELS = _catalog()
