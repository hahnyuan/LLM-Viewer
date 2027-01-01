import pytest
from transformers import AutoConfig, GPTJConfig, OPTConfig

from model_analyzer import ModelAnalyzer


@pytest.mark.parametrize("flash", [False, True])
@pytest.mark.parametrize("name,params", [
    ("EleutherAI/gpt-j-6B", GPTJConfig()),
    ("facebook/opt-125m", OPTConfig()),
    ("DiT-XL/2", None),
])
def test_dense_mlp_graph_matches_costs(monkeypatch, name, params, flash):
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **kw: params)
    analyzer = ModelAnalyzer(name, "nvidia_A100", source="huggingface" if params else "DiT")
    cfg = analyzer.config
    graph = cfg.flashattention_transformer_layer_graph if flash else cfg.transformer_layer_graph
    results = analyzer.analyze(128, 1, use_flashattention=flash)
    for stage in ("prefill", "decode"):
        assert "gate_proj" not in results[stage]
        assert set(results[stage]) - {"lm_head"} == set(graph) - {"input", "output"}


def test_request_state_is_not_shared(llama):
    from get_model_graph import get_analyer, _template
    _template.cache_clear()
    first = get_analyer(llama.model_id, llama.hardware, None)
    second = get_analyer(llama.model_id, llama.hardware, None)
    first.analyze(64, 1)
    second.analyze(16, 3)
    assert first.seqlen == 64
    assert first.results is not second.results
    _template.cache_clear()


def test_unavailable_int8_peak_returns_client_error(llama):
    from backend_app import app
    from get_model_graph import _template
    _template.cache_clear()
    config = dict(stage="decode", seq_length=64, gen_length=1, batch_size=1,
                  tp_size=1, a_quant="INT8", w_quant="INT8", kv_quant="INT8",
                  use_flashattention=False)
    response = app.test_client().post("/get_graph", json=dict(
        model_id=llama.model_id, hardware="intel_13900k", inference_config=config))
    _template.cache_clear()
    assert response.status_code == 400
    assert "INT8" in response.json["error"]
