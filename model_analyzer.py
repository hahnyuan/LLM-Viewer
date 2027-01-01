import os
import importlib
import importlib.util
from hardwares.hardware_params import hardware_params
from roofline_model import roofline_analyze
from pathlib import Path
from utils import str_number, str_number_time
import math

ALL_DATA_NAMES = [
    "OPs",
    "memory_access",
    "load_weight",
    "load_act",
    "store_act",
    "load_kv_cache",
    "store_kv_cache",
    "inference_time",
    "communication_bytes",
    "communication_time",
]


def peak_activations(graph, results, input_bytes):
    """Peak live bytes for one block, with out-of-place ops in graph order."""
    last_use = {source: name for name, inputs in graph.items() for source in inputs}
    live = {"input": input_bytes}
    peak = input_bytes
    for name, inputs in graph.items():
        if name == "input":
            continue
        if name == "output":
            break
        op = results[name]
        # K/V live in the separately counted cache. Fused attention charges
        # two writes of O, but only one output buffer is live.
        live[name] = op["store_act"] / (2 if name == "fused_attention" else 1)
        peak = max(peak, sum(live.values()))
        for source in inputs:
            if last_use[source] == name:
                live.pop(source)
    return peak


class ModelAnalyzer:
    def __init__(self, model_id, hardware, config_file=None, source="huggingface",
                 *, compute_efficiency=1.0, bandwidth_efficiency=1.0):
        """
        source: 'huggingface' or 'DiT'
        """
        self.model_id = model_id
        self.hardware = hardware
        if not (0 < compute_efficiency <= 1 and 0 < bandwidth_efficiency <= 1):
            raise ValueError("Compute and bandwidth efficiencies must be in (0, 1]")
        self.compute_efficiency = compute_efficiency
        self.bandwidth_efficiency = bandwidth_efficiency
        if source == "huggingface" and os.getenv("LLM_VIEWER_OFFLINE") == "1":
            # Compatibility endpoint: translate our offline presets to the 0.4 adapters.
            from catalog import MODELS
            from types import SimpleNamespace
            model = MODELS[model_id]
            block = model["layers"][0]
            model_type = {"GPT-J": "gptj", "ChatGLM": "chatglm", "OPT": "opt"}.get(
                model["family"], "llama")
            self.model_params = SimpleNamespace(
                hidden_size=model["hidden"], n_embd=model["hidden"], vocab_size=model["vocab"],
                padded_vocab_size=model["vocab"], num_hidden_layers=len(model["layers"]),
                num_layers=len(model["layers"]), intermediate_size=block["ffn"], ffn_dim=block["ffn"],
                ffn_hidden_size=block["ffn"], num_attention_heads=block["heads"],
                num_key_value_heads=block["kv_heads"], multi_query_attention=True,
                multi_query_group_num=block["kv_heads"],
                activation_function="relu" if model_type == "opt" else "gelu",
            )
        elif source == "huggingface":
            from transformers import AutoConfig
            # Read standard HF config data, never execute code from a model repo.
            # ChatGLM ships its own Config class: the raw fields suffice here.
            try:
                self.model_params = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
            except ValueError:
                from transformers import PretrainedConfig
                from types import SimpleNamespace
                raw, _ = PretrainedConfig.get_config_dict(model_id)
                self.model_params = SimpleNamespace(**raw)
            model_type = getattr(self.model_params, "model_type", None)
        else:
            module = importlib.import_module(f"model_params.{source}")
            self.model_params = module.model_params[model_id]
            model_type = source

        if config_file is None:
            adapters = {"llama": "Llama", "qwen2": "Llama", "opt": "opt",
                        "gptj": "gpt-j-6B", "chatglm": "chatglm3", "DiT": "DiT"}
            adapter = adapters.get(model_type)
            if adapter is None:
                raise ValueError(f"Unsupported model_type {model_type!r} for {model_id}. "
                                 "Specify a compatible adapter with --config_file.")
            self.config = importlib.import_module(f"configs.{adapter}")
        else:
            # Explicitly supplied local Python adapter, not the model config.json.
            path = Path(config_file)
            if path.is_file():
                spec = importlib.util.spec_from_file_location("custom_adapter", path)
                if spec is None:
                    raise ValueError("Expected a Python adapter file (.py)")
                self.config = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(self.config)
            else:
                self.config = importlib.import_module(str(config_file).removesuffix(".py").replace("/", "."))

        # temporary variables
        self.results = None
        self.w_bit = None
        self.a_bit = None
        self.kv_bit = None
        self.batchsize = None
        self.seqlen = None

    def _analyze_to_results(
        self,
        stage,
        name,
        OPs=0,
        load_weight=0,
        load_act=0,
        store_act=0,
        load_kv_cache=0,
        store_kv_cache=0,
    ):

        bandwidth, max_OPS, onchip_buffer = self.get_hardware_info()
        memory_access = load_weight + load_act + store_act + load_kv_cache + store_kv_cache
        arithmetic_intensity, performance, bound = roofline_analyze(bandwidth, max_OPS, OPs, memory_access)
        inference_time = OPs / performance
        self.results[stage][name] = {
            "OPs": OPs,
            "memory_access": memory_access,
            "arithmetic_intensity": arithmetic_intensity,
            "performance": performance,
            "bound": bound,
            "load_weight": load_weight,
            "load_act": load_act,
            "store_act": store_act,
            "load_kv_cache": load_kv_cache,
            "store_kv_cache": store_kv_cache,
            "inference_time": inference_time,
            "communication_bytes": 0,
            "communication_time": 0,
        }

    def save_csv(self, save_path=None):
        if save_path is None:
            model = Path(self.model_id)
            relative = model.name if model.is_absolute() or ".." in model.parts else model
            output = Path("output") / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            save_path = str(output)

        decode_file_name = f"{save_path}_decode.csv"
        prefill_file_name = f"{save_path}_prefill.csv"
        print(f"save to {decode_file_name} and {prefill_file_name}")

        for file_name, stage in [
            (decode_file_name, "decode"),
            (prefill_file_name, "prefill"),
        ]:
            with open(file_name, "a+") as f:

                f.write(
                    f"\n\n=== {self.model_id} {self.hardware} w_bit={self.w_bit} a_bit={self.a_bit} kv_bit={self.kv_bit} batchsize={self.batchsize} seqlen={self.seqlen} tp_size={self.tp_size} ===\n"
                )
                # legend
                f.write(
                    f"layer_name,OPs,Access,arithmetic_intensity,performance,bound,load_weight,load_act,store_act,load_kv_cache,store_kv_cache,inference_time,communication_bytes,communication_time\n"
                )
            with open(file_name, "a+") as f:
                for layer_name, result in self.results[stage].items():
                    f.write(
                        f"{layer_name},{str_number(result['OPs'])},{str_number(result['memory_access'])}B,{str_number(result['arithmetic_intensity'])},{str_number(result['performance'])},"
                        f"{result['bound']},{str_number(result['load_weight'])}B,{str_number(result['load_act'])}B,{str_number(result['store_act'])}B,{str_number(result['load_kv_cache'])}B,"
                        f"{str_number(result['store_kv_cache'])}B,{str_number_time(result['inference_time'])}s,"
                        f"{str_number(result['communication_bytes'])}B,{str_number_time(result['communication_time'])}s\n"
                    )

    def analyze(
        self,
        seqlen,
        batchsize,
        w_bit=16,
        a_bit=16,
        kv_bit=None,
        use_flashattention=False,
        kv_token_ratio=1,
        tp_size: int = 1,
        link_gbps: float = 0,
    ):
        """
        seqlen: sequence length
        batchsize: batch size
        w_bit: weight bit
        a_bit: activation bit
        kv_bit: key and value bit. if it is None, it will be the same as a_bit
        use_flashattention: use flash attention/flash decoding
        kv_token_ratio: use this for KV compression
        tp_size: the number of devices for tensor parallelism to use

        return is a dict with the following format:
        {
            "decode": {
                    "layer_name": {
                            "OPs": "",
                            "memory_access": "",
                            "arithmetic_intensity": "",
                            "performance": "",
                            "bound": "",
                            "load_weight": "",
                            "load_act": "",
                            "store_act": "",
                            "load_kv_cache": "",
                            "store_kv_cache": "",
                            "inference_time": ""
                    }
            },
            "prefill": {
                    "layer_name": {
                            "OPs": "",
                            "memory_access": "",
                            "arithmetic_intensity": "",
                            "performance": "",
                            "bound": "",
                            "load_weight": "",
                            "load_act": "",
                            "store_act": "",
                            "load_kv_cache": "",
                            "store_kv_cache": "",
                            "inference_time": ""
                    }
            },
            "total_results": {
                "decode": {},
                "prefill": {}
            }
        }
        """
        if seqlen <= 0 or batchsize <= 0 or tp_size <= 0:
            raise ValueError("Sequence length, batch size and TP size must be positive")
        self.results = {"decode": {}, "prefill": {}}
        if kv_bit is None:
            kv_bit = a_bit
        self.w_bit = w_bit
        self.a_bit = a_bit
        self.kv_bit = kv_bit
        self.batchsize = batchsize
        self.seqlen = seqlen
        self.tp_size = tp_size

        w_byte = self.w_bit / 8
        a_byte = self.a_bit / 8
        kv_byte = self.kv_bit / 8

        config = self.config
        model_params = self.model_params
        num_attention_heads = config.get_num_attention_heads(model_params)
        hidden_size = config.get_hidden_size(model_params)
        num_key_value_heads = config.get_num_key_value_heads(model_params)
        num_hidden_layers = config.get_num_hidden_layers(model_params)

        if num_attention_heads % tp_size or num_key_value_heads % tp_size:
            raise ValueError("TP size must divide both attention and KV heads (no KV replication)")
        if hidden_size % num_attention_heads or config.get_intermediate_size(model_params) % tp_size:
            raise ValueError("Incompatible hidden size, attention heads or FFN sharding")
        head_size = hidden_size // num_attention_heads
        num_attention_heads //= tp_size
        num_key_value_heads //= tp_size
        linear_layers = config.get_linear_layers(model_params, tp_size)
        for name, (ic, oc) in linear_layers.items():
            # for linear layers
            is_kv_proj = name in ["k_proj", "v_proj"]
            is_normal_proj = not is_kv_proj
            self._analyze_to_results(
                "decode",
                name,
                OPs=ic * oc * batchsize * 2,
                load_weight=ic * oc * w_byte,
                load_act=ic * batchsize * a_byte,
                store_act=0 if is_kv_proj else oc * batchsize * a_byte,
                load_kv_cache=0,
                store_kv_cache=(0 if is_normal_proj else oc * batchsize * kv_byte),
            )
            # for prefill
            self._analyze_to_results(
                "prefill",
                name,
                OPs=ic * oc * batchsize * seqlen * 2,
                load_weight=ic * oc * w_byte,
                load_act=ic * batchsize * seqlen * a_byte,
                store_act=(0 if is_kv_proj else oc * batchsize * seqlen * a_byte),
                load_kv_cache=0,
                store_kv_cache=(0 if is_normal_proj else oc * batchsize * seqlen * kv_byte),
            )

        # Attention costs use each rank’s local heads.
        # for decode
        qk_matmul_OPs = seqlen * head_size * num_attention_heads * batchsize * 2
        sv_matmul_OPs = 1 * head_size * seqlen * num_attention_heads * batchsize * 2
        # the softmax operation takes five steps:
        # max_x=max(x)
        # x=x-max_x
        # x_exp=exp(x)
        # sum_x_exp=sum(x_exp)
        # y=x_exp/sum(x_exp)
        softmax_OPs = batchsize * num_attention_heads * seqlen * 1 * 5
        if use_flashattention:
            name = f"fused_attention"
            bandwidth, max_OPS, onchip_buffer = self.get_hardware_info()
            # flashattention-2 https://arxiv.org/pdf/2307.08691.pdf
            block_size_r = min(math.ceil(onchip_buffer / (kv_byte * head_size)), head_size)
            n_blocks_r = math.ceil(1 / block_size_r)
            q_numel = (1) * head_size * batchsize * num_attention_heads * a_byte
            o_numel = 1 * head_size * batchsize * num_attention_heads * a_byte
            self._analyze_to_results(
                "decode",
                name,
                OPs=qk_matmul_OPs + sv_matmul_OPs + softmax_OPs,
                load_weight=0,
                load_act=q_numel,
                store_act=o_numel * 2,  # initialize O and save O
                load_kv_cache=n_blocks_r * (seqlen) * head_size * batchsize * num_key_value_heads * kv_byte * 2,
                store_kv_cache=0,
            )

        else:
            name = f"qk_matmul"
            self._analyze_to_results(
                "decode",
                name,
                OPs=qk_matmul_OPs,
                load_weight=0,
                load_act=(1) * head_size * batchsize * num_attention_heads * a_byte,
                store_act=1 * seqlen * batchsize * num_attention_heads * a_byte,
                load_kv_cache=(seqlen) * head_size * batchsize * num_key_value_heads * kv_byte,
                store_kv_cache=0,
            )
            name = f"sv_matmul"
            self._analyze_to_results(
                "decode",
                name,
                OPs=sv_matmul_OPs,
                load_weight=0,
                load_act=(1 * seqlen * batchsize * num_attention_heads) * a_byte,
                store_act=1 * head_size * batchsize * num_attention_heads * a_byte,
                load_kv_cache=(seqlen * head_size * batchsize * num_key_value_heads) * kv_byte,
                store_kv_cache=0,
            )

            name = f"softmax"
            # max sub exp sum div
            self._analyze_to_results(
                "decode",
                name,
                OPs=softmax_OPs,
                load_weight=0,
                load_act=batchsize * num_attention_heads * seqlen * 1 * a_byte,
                store_act=batchsize * num_attention_heads * seqlen * 1 * a_byte,
                load_kv_cache=0,
                store_kv_cache=0,
            )

        for name in config.get_norm_layers(model_params):
            # sum sub pow sum div mul add
            self._analyze_to_results(
                "decode",
                name,
                OPs=batchsize * hidden_size * 1 * 7,
                load_weight=0,
                load_act=batchsize * hidden_size * 1 * a_byte,
                store_act=batchsize * hidden_size * 1 * a_byte,
                load_kv_cache=0,
                store_kv_cache=0,
            )

        for name in ["attn_add", "mlp_add"]:
            self._analyze_to_results(
                "decode",
                name,
                OPs=batchsize * hidden_size * 1,
                load_weight=0,
                load_act=batchsize * hidden_size * 1 * a_byte,
                store_act=batchsize * hidden_size * 1 * a_byte,
                load_kv_cache=0,
                store_kv_cache=0,
            )
        # Gated MLP: SiLU (negate, exp, add, reciprocal, multiply)
        # then multiply by the other branch. GELU uses a 5-op approximation.
        gated = "gate_proj" in linear_layers
        activation = getattr(model_params, "activation_function", "gelu")
        activation_ops = 6 if gated else (1 if activation == "relu" else 5)
        for stage, tokens in (("decode", 1), ("prefill", seqlen)):
            elements = batchsize * tokens * linear_layers["up_proj"][1]
            self._analyze_to_results(
                stage, "mlp_act",
                OPs=elements * activation_ops,
                load_act=elements * a_byte * (2 if gated else 1),
                store_act=elements * a_byte,
            )

        # for prefill
        qk_matmul_OPs = seqlen * seqlen * head_size * num_attention_heads * batchsize * 2
        sv_matmul_OPs = seqlen * head_size * seqlen * num_attention_heads * batchsize * 2
        softmax_OPs = batchsize * num_attention_heads * seqlen * seqlen * 5
        if use_flashattention:
            name = f"fused_attention"
            bandwidth, max_OPS, onchip_buffer = self.get_hardware_info()
            # flashattention-2 https://arxiv.org/pdf/2307.08691.pdf
            block_size_r = min(math.ceil(onchip_buffer / (kv_byte * head_size)), head_size)
            n_blocks_r = math.ceil(seqlen / block_size_r)
            q_numel = seqlen * head_size * batchsize * num_attention_heads * a_byte
            o_numel = seqlen * head_size * batchsize * num_attention_heads * a_byte
            self._analyze_to_results(
                "prefill",
                name,
                OPs=qk_matmul_OPs + sv_matmul_OPs + softmax_OPs,
                load_weight=0,
                load_act=q_numel,
                store_act=o_numel * 2,  # initialize O and save O
                load_kv_cache=n_blocks_r * (seqlen) * head_size * batchsize * num_key_value_heads * kv_byte * 2,
                store_kv_cache=0,
            )
        else:
            name = f"qk_matmul"
            self._analyze_to_results(
                "prefill",
                name,
                OPs=qk_matmul_OPs,
                load_weight=0,
                load_act=seqlen * head_size * batchsize * num_attention_heads * a_byte,
                store_act=seqlen * seqlen * batchsize * num_attention_heads * a_byte,
                load_kv_cache=seqlen * head_size * batchsize * num_key_value_heads * kv_byte,
                store_kv_cache=0,
            )
            name = f"sv_matmul"
            self._analyze_to_results(
                "prefill",
                name,
                OPs=sv_matmul_OPs,
                load_weight=0,
                load_act=seqlen * seqlen * batchsize * num_attention_heads * a_byte,
                store_act=seqlen * head_size * batchsize * num_attention_heads * a_byte,
                load_kv_cache=seqlen * head_size * batchsize * num_key_value_heads * kv_byte,
                store_kv_cache=0,
            )
            name = f"softmax"
            self._analyze_to_results(
                "prefill",
                name,
                OPs=softmax_OPs,
                load_weight=0,
                load_act=batchsize * num_attention_heads * seqlen * seqlen * a_byte,
                store_act=batchsize * num_attention_heads * seqlen * seqlen * a_byte,
                load_kv_cache=0,
                store_kv_cache=0,
            )
        for name in config.get_norm_layers(model_params):
            self._analyze_to_results(
                "prefill",
                name,
                OPs=batchsize * hidden_size * seqlen * 7,
                load_weight=0,
                load_act=batchsize * hidden_size * seqlen * a_byte,
                store_act=batchsize * hidden_size * seqlen * a_byte,
                load_kv_cache=0,
                store_kv_cache=0,
            )
        for name in ["attn_add", "mlp_add"]:
            self._analyze_to_results(
                "prefill",
                name,
                OPs=batchsize * hidden_size * seqlen * 1,
                load_weight=0,
                load_act=batchsize * hidden_size * seqlen * a_byte,
                store_act=batchsize * hidden_size * seqlen * a_byte,
                load_kv_cache=0,
                store_kv_cache=0,
            )

        # Ring all-reduce after both row-parallel projections. Link rate is
        # effective outbound GB/s per rank, not aggregate duplex bandwidth.
        if not math.isfinite(link_gbps) or link_gbps < 0:
            raise ValueError("Link bandwidth must be a nonnegative finite number")
        if tp_size > 1:
            for stage, tokens in (("prefill", seqlen), ("decode", 1)):
                payload = batchsize * tokens * hidden_size * a_byte
                traffic = 2 * (tp_size - 1) / tp_size * payload
                seconds = traffic / (link_gbps * 1e9) if link_gbps else 0
                for name in ("attn_all_reduce", "mlp_all_reduce"):
                    op = dict.fromkeys(ALL_DATA_NAMES, 0)
                    op.update(bound="communication", performance=0, arithmetic_intensity=0,
                              communication_bytes=traffic, communication_time=seconds,
                              inference_time=seconds)
                    self.results[stage][name] = op

        # compute total
        total_results = {"decode": {}, "prefill": {}}
        for data_name in ALL_DATA_NAMES:
            total_results["decode"][data_name] = 0
            total_results["prefill"][data_name] = 0
        for stage in ["decode", "prefill"]:
            for layer_name, result in self.results[stage].items():
                for data_name in ALL_DATA_NAMES:
                    total_results[stage][data_name] += result[data_name] * num_hidden_layers

        graph = (config.flashattention_transformer_layer_graph if use_flashattention
                 else config.transformer_layer_graph)
        args = {"batchsize": batchsize, "a_byte": a_byte, "w_byte": w_byte}
        post_peak = {"prefill": 0, "decode": 0}
        for layer in config.post_process(model_params, args):
            self._analyze_to_results(**layer)
            stage = layer["stage"]
            result = self.results[stage][layer["name"]]
            for key in ALL_DATA_NAMES:
                total_results[stage][key] += result[key]
            post_peak[stage] = max(post_peak[stage], result["load_act"] + result["store_act"])

        # seqlen is the total context including the current K/V in decode.
        cache = total_results["prefill"]["store_kv_cache"]
        for stage, tokens in (("prefill", seqlen), ("decode", 1)):
            total = total_results[stage]
            weight = total["load_weight"]
            block_peak = peak_activations(graph, self.results[stage],
                                           batchsize * tokens * hidden_size * a_byte)
            tmp = max(block_peak, post_peak[stage])
            total.update(memory_consumption=weight + cache + tmp,
                         memory_consumption_weight=weight,
                         memory_consumption_kv_cache=cache,
                         memory_consumption_tmp_act=tmp)

        self.results["total_results"] = total_results
        return self.results

    def analyze_chat(self, prompt_len, gen_len, **settings):
        """Generate N output tokens: prefill emits the first, then N-1 decodes."""
        if gen_len < 1:
            raise ValueError("gen_len must be positive")
        result = self.analyze(prompt_len, **settings)
        totals = result["total_results"]
        chat = totals["chat"] = totals["prefill"].copy()
        nodes = result["chat"] = {k: v.copy() for k, v in result["prefill"].items()}
        for length in range(prompt_len + 1, prompt_len + gen_len):
            step = self.analyze(length, **settings)
            for key, value in step["total_results"]["decode"].items():
                if key.startswith("memory_consumption"):
                    chat[key] = max(chat[key], value)
                else:
                    chat[key] += value
            for name, op in step["decode"].items():
                if nodes[name]["bound"] != op["bound"]:
                    nodes[name]["bound"] = "mixed"
                for key in ALL_DATA_NAMES:
                    nodes[name][key] += op[key]
        for node in nodes.values():
            if node["bound"] == "communication":
                continue
            node["arithmetic_intensity"] = node["OPs"] / node["memory_access"]
            node["performance"] = node["OPs"] / node["inference_time"]
        self.results = result
        self.seqlen = prompt_len
        return result

    def analyze_generate_task(
        self, prompt_len, gen_len, batchsize, w_bit=16, a_bit=16, kv_bit=None,
        use_flashattention=False, tp_size=1, link_gbps=0,
    ):
        totals = self.analyze_chat(
            prompt_len, gen_len, batchsize=batchsize, w_bit=w_bit, a_bit=a_bit,
            kv_bit=kv_bit, use_flashattention=use_flashattention, tp_size=tp_size, link_gbps=link_gbps,
        )["total_results"]
        elapsed = totals["chat"]["inference_time"]
        return {"inference_time": elapsed, "prefill_time": totals["prefill"]["inference_time"],
                "throughput": batchsize * gen_len / elapsed}

    def get_hardware_info(self):
        bandwidth = hardware_params[self.hardware]["bandwidth"]
        if self.w_bit <= 8 and self.a_bit <= 8 and self.kv_bit <= 8:
            if "INT8" not in hardware_params[self.hardware]:
                raise ValueError(f"No INT8 peak configured for {self.hardware}")
            max_OPS = hardware_params[self.hardware]["INT8"]
        else:
            max_OPS = hardware_params[self.hardware]["FP16"]
        onchip_buffer = hardware_params[self.hardware]["onchip_buffer"]
        return (bandwidth * self.bandwidth_efficiency,
                max_OPS * self.compute_efficiency, onchip_buffer)

    def get_model_info(self):
        if self.config.get_num_attention_heads(self.model_params) != self.config.get_num_key_value_heads(
            self.model_params
        ):
            GQA = True
        else:
            GQA = False

        info = {"GQA": GQA}  # group query attention
        return info
