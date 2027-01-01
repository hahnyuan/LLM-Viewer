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


def test_ring_cost_and_graph(llama):
    from get_model_graph import get_model_graph, _template
    _template.cache_clear()
    settings = dict(stage="chat", seq_length=64, gen_length=4, batch_size=2,
                    tp_size=2, link_gbps=100, a_quant="FP16", w_quant="FP16",
                    kv_quant="FP16", use_flashattention=True)
    nodes, edges, totals, _ = get_model_graph(llama.model_id, llama.hardware, None, settings)
    _template.cache_clear()
    assert {"source": "out_proj", "target": "attn_all_reduce"} in edges
    assert {"source": "mlp_all_reduce", "target": "mlp_add"} in edges
    assert sum(n["id"].endswith("all_reduce") for n in nodes) == 2
    expected = (64 + 3) * 2 * 512 * 2 * 2 * 3
    assert totals["chat"]["communication_bytes"] == expected
    baseline = llama.analyze_generate_task(64, 4, 2, use_flashattention=True, tp_size=2)
    assert totals["chat"]["inference_time"] == pytest.approx(baseline["inference_time"] + expected / 1e11)
