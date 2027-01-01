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
