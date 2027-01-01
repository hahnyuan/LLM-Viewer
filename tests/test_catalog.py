"""Check architecture invariants independently of the cost model."""
from collections import Counter

import pytest

from catalog import MODELS, parse_config


def test_original_presets_still_available_without_downloads():
    expected = {f"facebook/opt-{size}" for size in ("125m", "1.3b", "2.7b", "6.7b", "30b", "66b")}
    expected.update(f"meta-llama/Llama-2-{size}-hf" for size in ("7b", "13b", "70b"))
    expected.update(("EleutherAI/gpt-j-6B", "THUDM/chatglm3-6b", "Qwen/Qwen2.5-7B-Instruct"))
    assert expected <= MODELS.keys()
    assert MODELS["facebook/opt-125m"]["tied"]
    assert not MODELS["facebook/opt-125m"]["layers"][0]["gated"]
    assert MODELS["THUDM/chatglm3-6b"]["layers"][0]["kv_heads"] == 2


@pytest.mark.parametrize("model_id,kinds,routed", [
    ("Amazon-FMR/Ergo", dict(full=16, window=48), 63),
    ("deepseek-ai/DeepSeek-V4.1-Flash-1214", dict(window=2, sparse=38), 40),
    ("zai-org/GLM-5.4", dict(sparse=106), 103),
    ("thinkingmachines/Inkling-2-Small", dict(full=8, window=40), 48),
    ("IFM/K2-Horizon-375B-A23B", dict(full=61), 58),
    ("moonshotai/Kimi-K3.1-Pro", dict(linear=69, sparse=24), 92),
    ("inclusionAI/Ling-3.3-flash", dict(linear=63, sparse=9), 68),
    ("mistralai/NemoChonk-Flash-422B-A24B-Preview", dict(linear=40, ffn=40, sparse=12), 36),
    ("meta-models/Muse-Glimmer-1.5-30B", dict(window=39, full=13), 0),
    ("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", dict(mamba=40, ffn=40, full=8), 40),
    ("Qwen/Qwen4-35B-A3B", dict(linear=30, sparse=10), 40),
    ("reflection/Beam-1.0-501B-A23B", dict(window=43, full=9), 49),
    ("XingChen-AGI/Xing4.1-Flash", dict(sparse=45), 42),
])
def test_featured_architectures(model_id, kinds, routed):
    model = MODELS[model_id]
    assert model["aa"] and model["source"].startswith("https://huggingface.co/" + model_id + "/")
    assert model["context"] > 0
    assert Counter(layer["kind"] for layer in model["layers"]) == kinds
    assert sum("experts" in layer for layer in model["layers"]) == routed


def test_hybrid_and_shared_components():
    ergo = MODELS["Amazon-FMR/Ergo"]["layers"]
    assert not ergo[0]["gated"] and not ergo[-1]["gated"]
    assert ergo[1]["shared_ffn"] == 8192
    kimi = MODELS["moonshotai/Kimi-K3.1-Pro"]
    assert kimi["vision"]["head_dim"] == 128
    assert kimi["layers"][3]["expert_hidden"] == 3584
    assert kimi["layers"][3]["index_topk"] == 2048
    assert kimi["layers"][-2]["kind"] == kimi["layers"][-1]["kind"] == "sparse"
    glm = MODELS["zai-org/GLM-5.4"]["layers"]
    assert len({layer.get("weight_group", i) for i, layer in enumerate(glm)}) == 78
    v4 = MODELS["deepseek-ai/DeepSeek-V4.1-Flash-1214"]["layers"]
    assert all(layer["kv_heads"] == 1 for layer in v4)
    assert [i for i, layer in enumerate(v4) if layer.get("kv_shared") is False] == [2, 8, 14, 20]
    mistral = MODELS["mistralai/NemoChonk-Flash-422B-A24B-Preview"]["layers"]
    assert (mistral[0]["key_dim"], mistral[0]["value_dim"], mistral[0]["ffn"]) == (128, 64, 0)
    assert mistral[1]["ffn"] == 22528 and mistral[6]["expert_hidden"] == 1536


def test_classic_architectures():
    v3 = MODELS["deepseek-ai/DeepSeek-V3"]["layers"]
    assert (v3[0]["head_dim"], v3[0]["v_dim"], v3[0]["kv_rank"]) == (192, 128, 512)
    assert "experts" not in v3[2] and v3[3]["experts"] == 256
    assert [l["kind"] for l in MODELS["openai/gpt-oss-20b"]["layers"][:2]] == ["window", "full"]
    assert MODELS["llava-hf/llava-1.5-7b-hf"]["vision"]["layers"] == 24
    llama4 = MODELS["meta-llama/Llama-4-Maverick-17B-128E-Instruct"]["layers"]
    assert "experts" not in llama4[0] and llama4[1]["top_k"] == 1
    assert MODELS["google/gemma-3-4b-it"]["vision"]["merge"] == 4


def test_local_nested_config_without_repository_name_or_weights():
    local = dict(hidden_size=512, num_attention_heads=8, num_key_value_heads=2, num_hidden_layers=2,
                 intermediate_size=1024, vocab_size=32000, model_type="qwen2")
    m = parse_config(dict(text_config=local))
    assert m["hidden"] == 512 and m["layers"][0]["kv_heads"] == 2
    for broken in (dict(num_hidden_layers=-1), dict(num_attention_heads=0),
                   dict(num_key_value_heads=3), dict(layer_types=["window"]),
                   dict(num_experts=2, num_experts_per_tok=3)):
        with pytest.raises(ValueError):
            parse_config({**local, **broken})
