import pytest


@pytest.mark.parametrize("flash", [False, True])
def test_rank_local_attention(llama, flash):
    single = llama.analyze(57, 3, use_flashattention=flash)
    parallel = llama.analyze(57, 3, tp_size=2, use_flashattention=flash)
    for stage in ("prefill", "decode"):
        ops = ["fused_attention"] if flash else ["qk_matmul", "sv_matmul", "softmax"]
        for name in ops:
            for field in ("OPs", "load_act", "store_act", "load_kv_cache"):
                assert parallel[stage][name][field] * 2 == single[stage][name][field]
    with pytest.raises(ValueError, match="KV heads"):
        llama.analyze(57, 3, tp_size=4)
