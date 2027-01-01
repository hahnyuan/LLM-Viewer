"""Inference layout: a pipeline stage has TP × DP ranks, reused by its MoE layers."""
from dataclasses import dataclass
from math import gcd


@dataclass(frozen=True)
class Layout:
    tp: int
    ep: int
    pp: int
    dp: int
    layers: int

    @property
    def devices(self):
        return self.tp * self.pp * self.dp

    @property
    def expert_tp(self):
        # Keep as many expert groups inside one attention TP group as possible.
        return self.tp // gcd(self.tp, self.ep)

    @property
    def joined_replicas(self):
        return self.ep // gcd(self.tp, self.ep)

    @property
    def expert_dp(self):
        return self.dp // self.joined_replicas

    def stage(self, position):
        """Map a one-based decoder position to a contiguous, zero-based stage."""
        size, extra = divmod(self.layers, self.pp)
        early = extra * (size + 1)
        if position <= early:
            return (position - 1) // (size + 1)
        return extra + (position - early - 1) // size


def plan(settings, layers):
    layout = Layout(settings["tp"], settings["ep"], settings["pp"], settings["dp"], len(layers))
    tp, ep = layout.tp, layout.ep
    if min(tp, ep, layout.dp, layout.pp) < 1 or layout.pp > len(layers):
        raise ValueError("Degrees must be positive and each pipeline stage needs a layer")
    if ep > 1 and not any(layer.get("experts") for layer in layers):
        raise ValueError("Expert parallelism requires a mixture-of-experts model")
    if (tp * layout.dp) % ep:
        raise ValueError("EP must divide TP × DP. For eight-way EP, try TP 8 or DP 8.")
    for layer in layers:
        experts = layer.get("experts", 0)
        if experts % ep:
            raise ValueError("EP must divide the number of routed experts")
        if experts:
            if layer["ffn"] % layout.expert_tp:
                raise ValueError("Expert TP must divide the routed expert width")
            shared = layer.get("shared_ffn", layer["ffn"] * layer.get("shared", 0))
            if shared % tp:
                raise ValueError("TP must divide the shared expert width")
        elif layer["ffn"] % tp:
            raise ValueError("TP must divide the dense feed-forward width")
        if layer["kind"] == "ffn":
            continue
        heads = layer.get("linear_heads", layer["heads"])
        keys = layer.get("linear_key_heads", layer["kv_heads"])
        if heads % tp or layer.get("o_groups", tp) % tp:
            raise ValueError("TP must divide attention heads and output groups")
        if max(keys, tp) % min(keys, tp):
            raise ValueError("KV heads cannot be divided or replicated evenly across TP ranks")
    return layout
