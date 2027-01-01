from copy import copy
from functools import lru_cache

from model_analyzer import ModelAnalyzer
from utils import str_number
import re
from backend_settings import avaliable_model_ids_sources

@lru_cache(maxsize=128)
def _template(model_id, hardware, config_path):
    return ModelAnalyzer(
        model_id, hardware, config_path,
        source=avaliable_model_ids_sources[model_id]["source"],
    )


def get_analyer(model_id, hardware, config_path) -> ModelAnalyzer:
    # Share the read-only config, but never mutable per-request results/settings.
    return copy(_template(model_id, hardware, config_path))


def get_quant_bit(dtype):
    if dtype == "FP16":
        return 16
    elif dtype == "INT8":
        return 8
    elif dtype == "INT4":
        return 4
    elif "bit" in dtype:
        bitwidth = int(re.findall(r"\d+", dtype)[0])
        return bitwidth
    else:
        raise ValueError(f"Unsupported dtype:{dtype}")


def get_model_graph(model_id, hardware, config_path, inference_config):

    # Roofline model
    w_bit = get_quant_bit(inference_config["w_quant"])
    a_bit = get_quant_bit(inference_config["a_quant"])
    kv_bit = get_quant_bit(inference_config["kv_quant"])
    seq_length = int(inference_config["seq_length"])
    batch_size = int(inference_config["batch_size"])
    use_flashattention = bool(inference_config["use_flashattention"])
    gen_length = int(inference_config["gen_length"])
    tp_size = int(inference_config["tp_size"])

    analyzer = get_analyer(model_id, hardware, config_path)
    settings = dict(batchsize=batch_size, w_bit=w_bit, a_bit=a_bit, kv_bit=kv_bit,
                    use_flashattention=use_flashattention, tp_size=tp_size,
                    link_gbps=float(inference_config.get("link_gbps", 0)))
    stage = inference_config["stage"]
    if stage not in {"prefill", "decode", "chat"}:
        raise ValueError("Unknown inference stage")
    if stage == "chat":
        if not 1 <= gen_length <= 4096:
            raise ValueError("GenerateLength must be between 1 and 4096")
        result = analyzer.analyze_chat(seq_length, gen_length, **settings)
    else:
        result = analyzer.analyze(seq_length, **settings)
    bandwidth, max_OPS, onchip_buffer = analyzer.get_hardware_info()
    GQA = analyzer.get_model_info()["GQA"]
    hardware_info = {
        "bandwidth": bandwidth,
        "max_OPS": max_OPS,
        "onchip_buffer": onchip_buffer,
    }

    nodes = []
    edges = []

    def write_to_node(name, OPs, memory_access, info, input_names=[]):
        node = {
            "label": name,
            "id": name,
            "description": f"OPs:{str_number(OPs)}, Access:{str_number(memory_access)}",
            "info": info,
        }
        if info.get("bound") == "communication":
            node["description"] = f"Ring traffic: {str_number(info['communication_bytes'])}B"
        if GQA and name in ["qk_matmul", "sv_matmul"]:
            node["label"] += "(GQA)"
        nodes.append(node)
        for input_name in input_names:
            edge = {"source": input_name, "target": name}
            edges.append(edge)

    if use_flashattention:
        layer_graph = analyzer.config.flashattention_transformer_layer_graph
    else:
        layer_graph = analyzer.config.transformer_layer_graph
    if tp_size > 1:
        reductions = {"out_proj": "attn_all_reduce", "down_proj": "mlp_all_reduce"}
        expanded = {}
        for name, inputs in layer_graph.items():
            expanded[name] = [reductions.get(source, source) for source in inputs]
            if name in reductions:
                expanded[reductions[name]] = [name]
        layer_graph = expanded
    total_results = result["total_results"]
    result = result[stage]

    for name, input_names in layer_graph.items():
        if name in ["input", "output"]:
            OPs = 0
            memory_access = 0
            info = {}
        else:
            OPs = result[name]["OPs"]
            memory_access = result[name]["memory_access"]
            info = result[name]
        write_to_node(name, OPs, memory_access, info, input_names)
    return nodes, edges, total_results, hardware_info
