"""Test parallel layouts using a 256-expert model and a hand-sized pipeline."""
import pytest

from catalog import parse_config
from inference import analyze


def qwen(**options):
    return analyze(dict(model="Qwen/Qwen4-35B-A3B", **options))


@pytest.mark.parametrize("ep,etp,local,width", [(1, 8, 256, 64), (4, 2, 64, 256), (8, 1, 32, 512)])
def test_within_tp_experts_reuse_the_same_eight_devices(ep, etp, local, width):
    result = qwen(tp=8, ep=ep, stage="decode")
    assert result["summary"]["gpus"] == 8
    assert result["summary"]["expert_tp"] == etp
    ops = {op["name"]: op for op in result["layers"][1]["ops"]}
    assert ops["Routed experts"]["weight"] == f"{local} × 3 × 2048 × {width}"
    assert ops["Routed experts"]["flops"] == 2 * 3 * 2048 * 512
    assert ("Dispatch · All-to-all" in ops) == (ep > 1)
    assert ("Combine · All-to-all" in ops) == (ep > 1)
    assert ("Experts · All-reduce" in ops) == (etp > 1)


def test_attention_replicas_share_experts_only_when_requested():
    opts = dict(hardware="nvidia_RTX5060", w_bits=4, stage="decode")
    base = qwen(**opts)["summary"]
    replicated = qwen(**opts, dp=8)["summary"]
    assert replicated["weights"] == base["weights"]
    assert replicated["throughput"] == pytest.approx(8 * base["throughput"])
    distributed = qwen(**opts, ep=8, dp=8)["summary"]
    assert distributed["weights"] < base["weights"]
    assert distributed["gpus"] == 8 and distributed["expert_dp"] == 1
    assert distributed["min_gpus"] >= 3
    with pytest.raises(ValueError, match="EP must divide TP"):
        qwen(tp=2, ep=4)


def test_uneven_pipeline_places_embeddings_and_head_on_their_actual_stages():
    model = parse_config(dict(hidden_size=64, intermediate_size=128, num_hidden_layers=5,
                              num_attention_heads=4, num_key_value_heads=2, vocab_size=1024))
    result = analyze(dict(pp=2, prompt=128, stage="prefill", link_us=10), model)
    first, last = result["pipeline"]
    assert first["cache"] / last["cache"] == pytest.approx(3 / 2)
    assert (first["weights"], last["weights"]) == (353024, 279168)
    output = result["layers"][-1]["ops"]
    assert output[-1]["name"] == "LM head"
    assert output[0]["name"] == "Pipeline transfer" and not output[0]["inputs"]
    assert result["summary"]["peak_stage"] == 1
    assert result["summary"]["memory"] == first["memory"]
    assert result["summary"]["communication"] == pytest.approx(10e-6)


def test_workspace_overflow_still_reports_smaller_batches_that_fit():
    options = dict(pp=2, hardware="nvidia_RTX5090", prompt=16384, output=2048, w_bits=4)
    small = qwen(batch=1, **options)["summary"]
    large = qwen(batch=64, **options)["summary"]
    assert large["memory"] > large["capacity"]
    assert large["max_batch"] == small["max_batch"] > 0
