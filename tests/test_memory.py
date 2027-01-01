def test_gated_mlp_and_output_projection(llama):
    result = llama.analyze(37, 3, tp_size=2)
    for stage, length in (("prefill", 37), ("decode", 1)):
        activation = result[stage]["mlp_act"]
        elements = 3 * length * (1536 // 2)
        assert activation["OPs"] == elements * 6
        assert activation["load_act"] == elements * 2 * 2
        assert activation["store_act"] == elements * 2
        head = result[stage]["lm_head"]
        assert head["OPs"] == 2 * 3 * 512 * 2048
        assert head["store_act"] == 3 * 2048 * 2
        assert head["load_act"] == 3 * 512 * 2


def test_peak_counts_live_tensors_not_all_writes(llama):
    result = llama.analyze(128, 2, use_flashattention=True)
    totals = result["total_results"]
    for stage in ("prefill", "decode"):
        total = totals[stage]
        assert total["memory_consumption_weight"] == total["load_weight"]
        assert total["load_weight"] > result[stage]["lm_head"]["load_weight"]
        assert total["memory_consumption_kv_cache"] == 2 * 128 * 2 * 64 * 2 * 2 * 3
    # Residual and three FFN tensors live at the gated activation.
    assert totals["prefill"]["memory_consumption_tmp_act"] == (512 + 3 * 1536) * 128 * 2 * 2
    llama.model_params.vocab_size = 100000
    decode = llama.analyze(128, 2)["total_results"]["decode"]
    assert decode["memory_consumption_tmp_act"] == (512 + 100000) * 2 * 2
