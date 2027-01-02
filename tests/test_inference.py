"""Analytical checks on independent shapes and the complete offline catalog."""
import math

import pytest

from catalog import MODELS, parse_config
from inference import analyze, catalog


@pytest.mark.parametrize("name", MODELS)
def test_complete_stage_and_shapes(name):
    model = MODELS[name]
    config = dict(model=name, prompt=257, output=5, image_size=224 if "vision" in model else 0)
    result = analyze(config)
    summary = result["summary"]
    assert summary["params"] >= summary["active_params"] > 0
    assert math.isclose(summary["latency"], summary["ttft"] + 4 * summary["tpot"])
    assert math.isclose(summary["throughput"] * summary["latency"], 5)
    for layer in result["layers"]:
        seen = set()
        for op in layer["ops"]:
            assert set(op["inputs"]) <= seen
            assert op["name"] not in seen
            assert op["input"] and op["output"]
            seen.add(op["name"])
    assert summary["params"] == analyze(dict(config, stage="decode"))["summary"]["params"]


def test_chat_rates_match_each_phase_at_its_own_context():
    # A 224 px image adds 7 × 7 merged patches to each of six sequences.
    config = dict(model="Qwen/Qwen4-35B-A3B", prompt=16384, image_size=224,
                  output=2048, batch=2, dp=3, hardware="nvidia_RTX5090", w_bits=4)
    chat = analyze(config)["summary"]
    prefill = analyze(dict(config, stage="prefill"))["summary"]
    step = analyze(dict(config, stage="decode", prompt=17408))["summary"]
    assert chat["prefill_latency"] == prefill["latency"]
    assert chat["prefill_throughput"] == prefill["throughput"]
    assert chat["prefill_throughput"] * chat["prefill_latency"] == pytest.approx(6 * (16384 + 49))
    assert chat["decode_steps"] == 2047
    assert chat["decode_latency"] == pytest.approx(2047 * step["latency"])
    assert chat["decode_throughput"] == step["throughput"]
    assert chat["decode_throughput"] * chat["decode_latency"] == pytest.approx(6 * 2047)
    assert chat["latency"] == pytest.approx(chat["prefill_latency"] + chat["decode_latency"])
    assert chat["throughput"] * chat["latency"] == pytest.approx(6 * 2048)


def test_skipped_phase_has_no_rate():
    config = dict(model="facebook/opt-125m", prompt=128, output=1)
    for stage in ("chat", "prefill"):
        report = analyze(dict(config, stage=stage))["summary"]
        assert report["decode_steps"] == report["decode_latency"] == 0
        assert report["decode_throughput"] is None
        assert report["prefill_latency"] == report["latency"]
    decode = analyze(dict(config, stage="decode"))["summary"]
    assert decode["prefill_latency"] == 0
    assert decode["prefill_throughput"] is None
    assert decode["decode_steps"] == 1
    assert decode["decode_latency"] == decode["latency"]
    assert decode["decode_throughput"] == decode["throughput"]


@pytest.mark.parametrize("stage,output,passes", [
    ("prefill", 8, 1), ("decode", 8, 1), ("chat", 1, 1), ("chat", 8, 8),
])
def test_kernel_launches_follow_local_calls_not_tokens_or_links(stage, output, passes):
    model = parse_config(dict(hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                              num_attention_heads=4, num_key_value_heads=2, vocab_size=1024))
    config = dict(stage=stage, prompt=128, output=output, batch=4, dp=2, tp=2, pp=2,
                  link_us=3, link_gbps=100, overlap=0.5)
    base = analyze(dict(config, kernel_launch_us=0), model)["summary"]
    report = analyze(dict(config, kernel_launch_us=1.25), model)
    s = report["summary"]
    # Embedding, three blocks of ten local calls, final norm and LM head.
    count = (1 + 3 * 10 + 2) * passes
    assert s["kernel_launches"] == count
    assert s["kernel_launch_time"] == pytest.approx(count * 1.25e-6)
    assert s["latency"] - base["latency"] == pytest.approx(s["kernel_launch_time"])
    for key in ("traffic", "ops", "memory", "communication", "compute_time", "memory_time"):
        assert s[key] == base[key]
    elapsed = sum(g["count"] * op["seconds"] for g in report["layers"] for op in g["ops"])
    assert elapsed == pytest.approx(s["compute_time"] + s["memory_time"] +
                                    s["communication"] + s["kernel_launch_time"])


def test_vision_launches_are_charged_only_on_prefill():
    config = dict(model="Qwen/Qwen4-35B-A3B", prompt=512, image_size=224, output=4)
    prefill = analyze(dict(config, stage="prefill"))["summary"]
    step = analyze(dict(config, stage="decode"))["summary"]
    chat = analyze(config)["summary"]
    assert prefill["kernel_launches"] > step["kernel_launches"]
    assert chat["kernel_launches"] == prefill["kernel_launches"] + 3 * step["kernel_launches"]
    assert chat["kernel_launch_time"] == pytest.approx(chat["kernel_launches"] * 1e-6)


def test_local_dense_layer_by_hand():
    model = parse_config(dict(hidden_size=64, intermediate_size=128, num_hidden_layers=1,
                              num_attention_heads=4, num_key_value_heads=2, vocab_size=1024))
    result = analyze(dict(prompt=12, batch=2, stage="prefill"), model)
    summary = result["summary"]
    assert summary["cache"] == 2 * 12 * 2 * 16 * 2 * 2
    assert summary["params"] == 64 * (2 * 1024 + 3 * 64 + 3 * 128 + 3)
    assert summary["throughput"] * summary["latency"] == pytest.approx(24)
    op = next(op for op in result["layers"][1]["ops"] if op["name"] == "Query")
    assert op["flops"] == 2 * 24 * 64 * 64


def test_parallel_communication_and_resident_memory():
    name = "Qwen/Qwen4-35B-A3B"
    base = analyze(dict(model=name, output=1))["summary"]
    scaled = analyze(dict(model=name, output=1, tp=2, ep=2, link_gbps=100))["summary"]
    assert scaled["communication"] > 0
    assert scaled["gpus"] == 2
    assert scaled["expert_tp"] == 1
    assert scaled["weights"] == analyze(dict(model=name, output=1, tp=2))["summary"]["weights"]
    assert scaled["params"] == base["params"]


def test_catalog_and_hybrid_capacity():
    assert len(catalog()["models"]) == len(MODELS)
    config = dict(model="Qwen/Qwen3.5-35B-A3B", stage="decode", batch=2)
    short, long = [analyze(dict(config, prompt=n))["summary"] for n in (128, 2048)]
    assert short["max_context"] == long["max_context"]
    assert short["cache"] < long["cache"] < 16 * short["cache"]


@pytest.mark.parametrize("setting", [dict(batch=0), dict(output=10**9), dict(link_gbps=-1),
                                      dict(ep=3), dict(a_bits=13), dict(kv_bits=3.5),
                                      dict(w_bits=32), dict(kv_bits=1.5),
                                      dict(kernel_launch_us=-1), dict(kernel_launch_us=True),
                                      dict(kernel_launch_us=float("nan")), dict(kernel_launch_us=1e8),
                                      dict(w_bits=True), dict(hardware={"memory_gb": 1})])
def test_reject_unsupported_request(setting):
    with pytest.raises(ValueError):
        analyze(dict(model="facebook/opt-125m", **setting))


def test_packed_widths_scale_weights_activations_and_cache_independently():
    base = dict(model="facebook/opt-125m", prompt=256, stage="prefill")
    reference = analyze(base)["summary"]
    widths = catalog()["bit_widths"]
    assert widths == [16, 8, 6, 5, 4, 3, 2, 1.58, 1]
    for bits in widths:
        for field, component in (("w_bits", "weights"), ("a_bits", "activations"), ("kv_bits", "cache")):
            result = analyze({**base, field: bits})["summary"]
            for key in ("weights", "activations", "cache"):
                ratio = bits / 16 if key == component else 1
                assert result[key] == pytest.approx(reference[key] * ratio)
            assert result["ops"] == reference["ops"]
