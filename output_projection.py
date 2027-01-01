def lm_head(hidden_size, vocab_size, args):
    """Project the last position of each sequence to vocabulary logits."""
    batch = args["batchsize"]
    return [
        dict(name="lm_head", stage=stage,
             OPs=2 * batch * hidden_size * vocab_size,
             load_weight=hidden_size * vocab_size * args["w_byte"],
             load_act=batch * hidden_size * args["a_byte"],
             store_act=batch * vocab_size * args["a_byte"])
        for stage in ("prefill", "decode")
    ]
