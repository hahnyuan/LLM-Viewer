"""Exercise both API generations without fetching weights or executing model code."""
from viewer_api import app
from get_model_graph import _template


def test_legacy_compatibility(monkeypatch):
    monkeypatch.setenv("LLM_VIEWER_OFFLINE", "1")
    _template.cache_clear()
    client = app.test_client()
    options = client.get("/get_avaliable").json
    cfg = dict(seq_length=64, batch_size=1, w_quant="FP16", a_quant="FP16",
               kv_quant="FP16", use_flashattention=True, tp_size=1, stage="chat", gen_length=4)
    for bad in (dict(w_quant="bit"), dict(batch_size=None), dict(use_flashattention="false")):
        invalid = client.post("/get_graph", json=dict(model_id="facebook/opt-125m",
                              hardware="nvidia_A100", inference_config={**cfg, **bad}))
        assert invalid.status_code == 400 and invalid.json["error"]
    for model in options["avaliable_model_ids"]:
        response = client.post("/get_graph", json=dict(
            model_id=model, hardware="nvidia_A100", inference_config=cfg))
        assert response.status_code == 200
        assert response.json["total_results"]["chat"]["memory_consumption"] > 0
    _template.cache_clear()


def test_offline_presets_and_errors():
    client = app.test_client()
    result = client.get("/api/catalog").json
    assert client.get("/readyz").json["models"] == len(result["models"])
    assert client.get("/healthz").status_code == 200
    for path in ("/analyze", "/api/analyze"):
        assert client.post(path, json={"model": "missing"}).status_code == 400
        payload = dict(model=result["models"][0]["id"], batch=2)
        report = client.post(path, json=payload).json
        assert report["summary"]["weights"] > 0
        assert client.post(path, json=payload).json == report


def test_sweep_preserves_order_and_reports_invalid_row():
    client = app.test_client()
    runs = [dict(model="facebook/opt-125m", batch=b) for b in (4, 1, 4, 2)]
    expected = [client.post("/api/analyze", json=run).json for run in runs]
    for path in ("/sweep", "/api/sweep"):
        assert client.post(path, json=runs).json == expected
        for bad in ([], runs * 6, {}, [None]):
            assert client.post(path, json=bad).status_code == 400
        error = client.post(path, json=[runs[0], {"model": "missing"}])
        assert error.status_code == 400 and "Run 2:" in error.json["error"]
