def get_num_attention_heads(model_params):
    return getattr(model_params, "num_attention_heads")

def get_hidden_size(model_params):
    return getattr(model_params, "hidden_size")

def get_num_key_value_heads(model_params):
    if getattr(model_params,"multi_query_attention"):
        return getattr(model_params, "multi_query_group_num")
    else:
        return getattr(model_params, "num_attention_heads")

def get_num_hidden_layers(model_params):
    return getattr(model_params, "num_layers")

def get_intermediate_size(model_params):
    return getattr(model_params, "ffn_hidden_size")

def get_vocab_size(model_params):
    return getattr(model_params, "padded_vocab_size")

def get_norm_layers(model_params):
    return ["attn_norm", "mlp_norm"]

def post_process(model_params, args):
    from output_projection import lm_head
    return lm_head(get_hidden_size(model_params), get_vocab_size(model_params), args)


def get_linear_layers(model_params, tp_size: int):    
    hidden_size=get_hidden_size(model_params)
    intermediate_size=get_intermediate_size(model_params)
    key_value_heads=get_num_key_value_heads(model_params)
    attention_heads=get_num_attention_heads(model_params)
    
    if tp_size > 1:
        assert hidden_size % tp_size == 0
        assert intermediate_size % tp_size == 0
        assert key_value_heads % tp_size == 0
    
    return {
        "q_proj": [hidden_size, hidden_size // tp_size],
        "k_proj": [hidden_size, hidden_size * key_value_heads // attention_heads // tp_size],
        "v_proj": [hidden_size, hidden_size * key_value_heads // attention_heads // tp_size],
        "out_proj": [hidden_size // tp_size, hidden_size],
        "gate_proj": [hidden_size, intermediate_size // tp_size],
        "up_proj": [hidden_size, intermediate_size // tp_size],
        "down_proj": [intermediate_size // tp_size, hidden_size]
    }

from configs.Llama import flashattention_transformer_layer_graph,transformer_layer_graph