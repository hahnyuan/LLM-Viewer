import pytest


@pytest.mark.parametrize("length", [17, 2048])
def test_flash_output_matches_attention_shape(llama, length):
    normal = llama.analyze(length, 3)
    flash = llama.analyze(length, 3, use_flashattention=True)
    for stage in ("prefill", "decode"):
        result = flash[stage]["fused_attention"]
        # Traffic model charges initialization and the final store of O.
        assert result["store_act"] == 2 * normal[stage]["sv_matmul"]["store_act"]


@pytest.mark.parametrize("kv_heads", [1, 2, 8])
def test_prefill_reads_full_query_and_grouped_key(llama, kv_heads):
    llama.model_params.num_key_value_heads = kv_heads
    ops = llama.analyze(129, 3, a_bit=16, kv_bit=8)["prefill"]
    assert ops["qk_matmul"]["load_act"] == ops["q_proj"]["store_act"] == 129 * 3 * 512 * 2
    assert ops["qk_matmul"]["load_kv_cache"] == 129 * 3 * kv_heads * 64
