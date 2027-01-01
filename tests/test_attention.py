import pytest


@pytest.mark.parametrize("length", [17, 2048])
def test_flash_output_matches_attention_shape(llama, length):
    normal = llama.analyze(length, 3)
    flash = llama.analyze(length, 3, use_flashattention=True)
    for stage in ("prefill", "decode"):
        result = flash[stage]["fused_attention"]
        # Traffic model charges initialization and the final store of O.
        assert result["store_act"] == 2 * normal[stage]["sv_matmul"]["store_act"]
