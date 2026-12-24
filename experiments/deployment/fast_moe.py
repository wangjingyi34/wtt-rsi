"""Deterministic single-sync sorted-grouped MoE forward for Qwen4MoeTextExperts.
Mathematically identical to eager (same top-k routing, gate/up/down weights and activation),
but replaces 2*num_experts GPU->CPU synchronizations per layer with one cumsum().tolist() sync.
"""
import torch
import torch.nn.functional as F


def fast_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    orig_dtype = hidden_states.dtype
    T, H = hidden_states.shape
    k = top_k_index.size(-1)
    E = self.num_experts
    flat_expert = top_k_index.reshape(-1)
    flat_weight = top_k_weights.reshape(-1)
    order = torch.argsort(flat_expert, stable=True)
    sorted_expert = flat_expert[order]
    counts = torch.bincount(sorted_expert, minlength=E)
    ends = counts.cumsum(0).tolist()  # single host sync per layer

    perm_token = order // k
    xs = hidden_states[perm_token]
    w_sorted = flat_weight[order]

    chunks = []
    start = 0
    for e, end in enumerate(ends):
        if start == end:
            continue
        xe = xs[start:end]
        gu = torch.mm(xe, self.gate_up_proj[e].t())
        gate, up = gu.chunk(2, dim=-1)
        h = self.act_fn(gate) * up
        ye = torch.mm(h, self.down_proj[e].t())
        chunks.append(ye)
        start = end
    if not chunks:
        return torch.zeros_like(hidden_states)
    out_sorted = torch.cat(chunks, dim=0)  # (T*k, H) in slot-sorted order
    out_sorted = out_sorted * w_sorted.to(out_sorted.dtype).unsqueeze(-1)

    inv_order = torch.empty_like(order)
    inv_order[order] = torch.arange(order.numel(), device=order.device)
    out_slots = out_sorted[inv_order]  # back to original flat (token, k) slot order
    return out_slots.view(T, k, H).sum(dim=1).to(orig_dtype)


def patch_experts_inplace(model):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts
    import types
    n = 0
    for m in model.modules():
        if isinstance(m, Qwen4MoeTextExperts):
            m.forward = types.MethodType(fast_experts_forward, m)
            n += 1
    return n
