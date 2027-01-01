import pytest

from model_analyzer import ModelAnalyzer


def test_bottlenecks_respond_to_separate_rates(llama):
    adjusted = ModelAnalyzer(llama.model_id, llama.hardware,
                             compute_efficiency=0.5, bandwidth_efficiency=0.8)
    original = llama.analyze(2048, 1)
    scaled = adjusted.analyze(2048, 1)
    for stage, factor in (("prefill", 0.5), ("decode", 0.8)):
        base = original[stage]["up_proj"]
        op = scaled[stage]["up_proj"]
        assert op["inference_time"] == pytest.approx(base["inference_time"] / factor)
        assert op["memory_access"] == base["memory_access"]
        assert op["OPs"] == base["OPs"]
    with pytest.raises(ValueError, match="efficiencies"):
        ModelAnalyzer(llama.model_id, llama.hardware, bandwidth_efficiency=0)
