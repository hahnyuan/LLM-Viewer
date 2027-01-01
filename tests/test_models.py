import json

import pytest

from model_analyzer import ModelAnalyzer


def test_local_qwen_without_name_hint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "opt-misleading-name"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(dict(
        model_type="qwen2", hidden_size=512, num_hidden_layers=2, intermediate_size=1024,
        num_attention_heads=8, num_key_value_heads=2, vocab_size=2048)))
    analyzer = ModelAnalyzer(str(model), "nvidia_A100")
    assert analyzer.analyze(64, 1)["prefill"]["k_proj"]["store_kv_cache"] == 64 * 128 * 2
    analyzer.save_csv()
    assert (tmp_path / "output" / "opt-misleading-name_prefill.csv").exists()


def test_explicit_local_adapter(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(dict(
        model_type="local_arch", hidden_size=512, num_hidden_layers=2, intermediate_size=1024,
        num_attention_heads=8, num_key_value_heads=2, vocab_size=2048)))
    with pytest.raises(ValueError, match="--config_file"):
        ModelAnalyzer(str(tmp_path), "nvidia_A100")
    adapter = tmp_path / "adapter.py"
    adapter.write_text("from configs.Llama import *")
    model = ModelAnalyzer(str(tmp_path), "nvidia_A100", adapter)
    assert model.analyze(64, 1)["decode"]["q_proj"]["OPs"] == 512 * 512 * 2
