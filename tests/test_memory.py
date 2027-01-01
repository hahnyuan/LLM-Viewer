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
