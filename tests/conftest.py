import pytest
from transformers import AutoConfig, LlamaConfig

from model_analyzer import ModelAnalyzer


@pytest.fixture
def llama(monkeypatch):
    config = LlamaConfig(hidden_size=512, num_attention_heads=8, num_key_value_heads=2,
                         num_hidden_layers=3, intermediate_size=1536, vocab_size=2048)
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **kw: config)
    return ModelAnalyzer("meta-llama/Llama-2-7b-hf", "nvidia_A100")
