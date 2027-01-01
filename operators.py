"""Estimate a single execution of a transformer block, in SI units."""
from math import ceil


def shape(*dims):
    return " × ".join(str(int(d)) for d in dims)


class Trace:
    """Per-rank work. Keep resident parameters separate from reads and writes."""

    def __init__(self, settings, batch, tokens, hidden):
        self.s = settings
        self.batch, self.tokens, self.h = batch, tokens, hidden
        self.n = batch * tokens
        self.a = settings["a_bits"] / 8
        self.w = settings["w_bits"] / 8
        self.k = settings["kv_bits"] / 8
        self.tp = settings["tp"]
        self.ops = []
        self.params = self.active = self.local = 0
        self.cache = self.scratch = self.buffers = 0

    def add(self, name, work, traffic, src, dst, weight="", parents=None, link=False):
        s = self.s
        if link:
            seconds = traffic / (s["link_gbps"] * 1e9) if s["link_gbps"] else 0
            seconds += s["link_us"] * 1e-6
            bound = "communication"
            self.buffers = max(self.buffers, traffic)
        else:
            compute = work / s["peak"]
            memory = traffic / s["bandwidth"]
            seconds = max(compute, memory)
            bound = "compute" if compute >= memory else "memory"
        if parents is None:
            parents = [self.ops[-1]["name"]] if self.ops else []
        self.ops.append(dict(name=name, flops=work, bytes=traffic, seconds=seconds,
                             input=src, output=dst, weight=weight, inputs=parents, bound=bound))
        return name

    def tensor(self, width):
        return shape(self.batch, self.tokens, width)

    def linear(self, name, x, y, shards=1, parents=None, tokens=None):
        n = self.n if tokens is None else tokens
        params = x * y
        self.local += params
        self.params += params * shards
        self.active += params * shards
        io = (x + y) * n * self.a
        self.scratch = max(self.scratch, io)
        view = self.tensor if tokens is None else lambda width: shape(n, width)
        return self.add(name, 2 * n * params, params * self.w + io,
                        view(x), view(y), shape(x, y), parents)

    def collective(self, name, width, ranks, scatter=False):
        if ranks == 1:
            return
        factor = (ranks - 1) / ranks * (1 if scatter else 2)
        data = self.tensor(width)
        self.add(name, 0, self.n * width * self.a * factor, data, data, link=True)

    def norm(self, name):
        size = self.tensor(self.h)
        self.params += self.h
        self.active += self.h
        self.local += self.h
        self.add(name, self.n * self.h * 7, self.h * (self.w + 2 * self.n * self.a),
                 size, size, shape(self.h))

    def ffn(self, layer):
        h, tp, n = self.h, self.tp, self.n
        f = layer["ffn"]
        branches = 2 if layer.get("gated", True) else 1
        self.norm("FFN norm")
        experts = layer.get("experts", 0)
        if not experts:
            inputs = [self.linear(name, h, f // tp, tp, ["FFN norm"])
                      for name in ("Up", "Gate")[:branches]]
            width = f // tp
            data = self.tensor(width)
            self.add("Activation", n * width * (6 if branches == 2 else 5),
                     n * width * (branches + 1) * self.a, data, data, parents=inputs)
            self.linear("Down", width, h, tp)
            self.scratch = max(self.scratch, (h + (branches + 1) * width) * n * self.a)
        else:
            ep, top = self.s["ep"], layer["top_k"]
            latent = layer.get("expert_hidden", h)
            self.linear("Router", h, experts)
            if latent != h:
                self.linear("Expert input", h, latent, parents=["FFN norm", "Router"])
            self.collective("Dispatch · All-to-all", latent * top, ep, scatter=True)
            if latent == h and ep > 1:
                self.ops[-1]["inputs"].append("FFN norm")
            # Uniform independent routing across tokens; no duplicate choices per token.
            touched = experts * (1 - (1 - top / experts) ** n)
            shared = layer.get("shared_ffn", f * layer.get("shared", 0))
            unit = (branches + 1) * latent * f
            shared_params = (branches + 1) * h * shared
            self.params += experts * unit + shared_params
            self.local += (experts * unit / ep + shared_params) / tp
            self.active += top * unit + shared_params
            self.add("Routed experts", 2 * n * top * unit / (ep * tp),
                     (touched * unit * self.w / tp + n * top * (2 * latent + 2 * f / tp) * self.a) / ep,
                     self.tensor(latent), self.tensor(latent), shape(experts // ep, branches + 1, latent, f // tp),
                     parents=["FFN norm", "Router"] if latent == h and ep == 1 else None)
            self.collective("Combine · All-to-all", latent * top, ep, scatter=True)
            if latent != h:
                self.linear("Expert output", latent, h)
            routed = self.ops[-1]["name"]
            if shared:
                self.add("Shared experts", 2 * n * shared_params / tp,
                         shared_params * self.w / tp + n * (2 * h + 2 * shared / tp) * self.a,
                         self.tensor(h), self.tensor(h), shape(branches + 1, h, shared // tp), ["FFN norm"])
                self.add("Merge", n * h, 3 * n * h * self.a, self.tensor(h), self.tensor(h),
                         parents=[routed, "Shared experts"])
            self.scratch = max(self.scratch, n * (h + 3 * (top * f / ep + shared) / tp) * self.a)
        self.collective("FFN · All-reduce", h, tp)

    def attention(self, layer, context):
        h, tp, n = self.h, self.tp, self.n
        kind, dim = layer["kind"], layer["head_dim"]
        self.norm("Attention norm")
        heads = layer["heads"] // tp
        kv = max(1, layer["kv_heads"] // tp)
        v = layer.get("v_dim", dim)
        q_rank = layer.get("q_rank", 0)
        if q_rank:
            self.linear("Query compression", h, q_rank)
        query = self.linear("Query", q_rank or h, heads * dim, tp)
        rank = layer.get("kv_rank", 0)
        if rank:
            cache_width = rank + layer.get("rope_dim", 0)
            key = self.linear("Latent KV", h, cache_width, parents=["Attention norm"])
            self.linear("KV expansion", rank, heads * (dim - layer.get("rope_dim", 0) + v), tp)
            key = "KV expansion"
        else:
            cache_width = kv * (dim if "o_rank" in layer else dim + v)
            key = self.linear("Key + value", h, cache_width, min(layer["kv_heads"], tp),
                              parents=["Attention norm"])

        # Sliding history plus indexed or compressed older tokens, if present.
        window = layer.get("window") or context
        retained = min(window, context)
        selected = retained
        if kind == "sparse":
            index_dim = layer.get("index_dim", 0)
            index_heads = layer.get("index_heads", 0)
            compressed = ceil(context / max(layer.get("compression", 1), 1))
            local = retained if layer.get("window") else 0
            retained = min(context, local + compressed)
            selected = min(context, local + min(compressed, layer.get("index_topk") or context))
            if index_dim and index_heads and not layer.get("index_shared"):
                projection = self.linear("Index projection", h, index_heads * index_dim,
                                         parents=["Attention norm"])
                self.cache += self.batch * compressed * index_dim * self.k
                self.add("Sparse index", 2 * n * compressed * index_dim * index_heads,
                         (n * index_heads + self.batch * compressed) * index_dim * self.a,
                         self.tensor(index_heads * index_dim), self.tensor(selected),
                         parents=[projection])
                key = [key, "Sparse index"]
        resident = min(window, context) if layer.get("kv_shared") else retained
        self.cache += self.batch * resident * cache_width * self.k
        pairs = n * heads * selected
        work = pairs * (2 * (dim + v) + 5)
        io = n * heads * (dim + v) * self.a + self.batch * retained * cache_width * self.k
        materialized = 0 if self.s["flash"] else pairs * self.a
        self.scratch = max(self.scratch, n * (h + heads * (dim + v)) * self.a + 2 * materialized)
        self.add("Fused attention" if self.s["flash"] else "Attention", work,
                 io + 4 * materialized, self.tensor(heads * dim), self.tensor(heads * v),
                 parents=[query] + (key if isinstance(key, list) else [key]))
        if "o_rank" in layer:
            groups = layer["o_groups"]
            rank = layer["o_rank"]
            local_groups = groups // tp
            params = heads * v * rank
            self.local += params
            self.params += params * tp
            self.active += params * tp
            group_io = n * (heads * v + local_groups * rank) * self.a
            self.scratch = max(self.scratch, group_io)
            self.add("Grouped output", 2 * n * params, params * self.w + group_io,
                     self.tensor(heads * v), self.tensor(local_groups * rank),
                     shape(local_groups, heads * v // local_groups, rank))
            self.linear("Output", groups * rank // tp, h, tp)
        else:
            self.linear("Output", heads * v, h, tp)
        self.collective("Attention · All-reduce", h, tp)

    def recurrent(self, layer):
        """Recurrent state is constant in sequence length, unlike a growing KV cache."""
        mamba = layer["kind"] == "mamba"
        tp = self.tp
        heads = layer["linear_heads"] // tp
        keys = max(1, layer["linear_key_heads"] // tp)
        k, v = layer["key_dim"], layer["value_dim"]
        depth = layer["state_dim"] if mamba else k
        conv = layer.get("conv", 1)
        channels = heads * v + 2 * keys * depth
        width = channels + heads * v + heads * (1 if mamba else 2)
        self.norm("State norm")
        self.linear("State input", self.h, width, tp)
        state = heads * depth * v + (conv - 1) * channels
        self.cache += self.batch * state * self.k
        kernel = conv * channels
        self.local += kernel
        self.params += kernel * tp
        self.active += kernel * tp
        self.add("Causal convolution", 2 * self.n * kernel,
                 2 * self.n * channels * self.a + kernel * self.w,
                 self.tensor(channels), self.tensor(channels), shape(channels, conv))
        self.add("Selective scan" if mamba else "Linear attention",
                 self.n * heads * depth * v * (5 if mamba else 6),
                 self.batch * state * self.k * 2 + self.n * (width + heads * v) * self.a,
                 self.tensor(width), self.tensor(heads * v))
        self.linear("Output", heads * v, self.h, tp)
        self.collective("State · All-reduce", self.h, tp)

    def block(self, layer, context):
        if layer["kind"] in ("linear", "mamba"):
            self.recurrent(layer)
        elif layer["kind"] != "ffn":
            self.attention(layer, context)
        if layer["ffn"]:
            self.ffn(layer)
        return self
