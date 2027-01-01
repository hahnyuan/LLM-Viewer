import pytest
from transformers import AutoConfig, OPTConfig

from backend_app import app
from get_model_graph import _template
from model_analyzer import ModelAnalyzer


@pytest.mark.parametrize("n,tp", [(1, 1), (5, 2), (1024, 1)])
def test_chat_preserves_prefill_and_peaks(monkeypatch, n, tp):
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **kw: OPTConfig())
    _template.cache_clear()
    model = ModelAnalyzer("facebook/opt-125m", "nvidia_A100")
    config = dict(seq_length=128, batch_size=1, w_quant="FP16", a_quant="FP16",
                  kv_quant="FP16", use_flashattention=False, tp_size=tp, stage="chat", gen_length=n)
    response = app.test_client().post("/get_graph", json=dict(
        model_id=model.model_id, hardware=model.hardware, inference_config=config))
    _template.cache_clear()
    assert response.status_code == 200
    data = response.get_json()
    nodes = data["nodes"]
    assert len(nodes) == len({x["id"] for x in nodes})
    totals = data["total_results"]
    pre = model.analyze(128, 1, tp_size=tp)["total_results"]["prefill"]
    assert totals["prefill"] == pre
    chat = totals["chat"]
    last = model.analyze(127 + n, 1, tp_size=tp)["total_results"]["decode"]
    assert chat["memory_consumption_weight"] == pre["memory_consumption_weight"]
    assert chat["memory_consumption"] == max(pre["memory_consumption"], last["memory_consumption"])
    assert chat["memory_consumption_kv_cache"] == last["memory_consumption_kv_cache"]
    assert chat["load_weight"] == n * pre["load_weight"]
    cli = model.analyze_generate_task(128, n, 1, tp_size=tp)
    assert cli["throughput"] == n / chat["inference_time"]
    if n == 1:
        assert chat == pre
