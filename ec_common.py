"""Shared injection forward + readout for the E-C transplant experiments."""

import torch
import torch.nn.functional as F

from talkie.model import apply_rotary_emb as rope


def forward_inject(model, input_ids, cache=None, inject=None, ratio=1.0,
                   record_layers=()):
    """forward_with_cache with additive steering at the final position.

    inject: {layer_index: unit direction}; added after the block's full
    computation (post embed_skip, matching where the lens reads), scaled to
    ratio x the current residual norm at that position.
    """
    x = model.embed(input_ids)
    x = F.rms_norm(x, (x.shape[-1],))
    emb_res = x
    b, s = input_ids.shape
    past = 0 if cache is None else int(cache[0][0].shape[1])
    cos_sin = (model.cos[:, past:past + s], model.sin[:, past:past + s])
    inject = inject or {}
    wanted = set(record_layers)
    new_cache, acts = [], {}
    for li, block in enumerate(model.blocks):
        nrm = F.rms_norm(x, (x.shape[-1],))
        at = block.attn
        q = at.attn_query(nrm).view(b, s, at.n_head, at.head_dim)
        k = at.attn_key(nrm).view_as(q)
        v = at.attn_value(nrm).view_as(q)
        q, k = rope(q, *cos_sin), rope(k, *cos_sin)
        q = F.rms_norm(q, (q.size(-1),))
        k = F.rms_norm(k, (k.size(-1),))
        q = at.head_gain(q)
        if cache is not None:
            k = torch.cat([cache[li][0], k], dim=1)
            v = torch.cat([cache[li][1], v], dim=1)
        new_cache.append((k, v))
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=cache is None,
        ).transpose(1, 2).contiguous().view_as(nrm)
        x = x + block.attn_gain(at.attn_resid(y))
        x = x + block.mlp_gain(block.mlp(F.rms_norm(x, (x.shape[-1],))))
        x = x + block.embed_skip(emb_res)
        if li in inject:
            d = inject[li].to(device=x.device, dtype=x.dtype)
            norm = x[:, -1].norm(dim=-1, keepdim=True)
            x[:, -1] = x[:, -1] + ratio * norm * d
        if li in wanted:
            acts[li] = x[:, -1].float()
    final = F.rms_norm(x[:, -1], (x.shape[-1],))
    logits = F.linear(final, model.lm_head_gain(model.lm_head)).float()
    return logits, tuple(new_cache), acts


def readout_top(rt, lm_head, acts, k=100):
    """Union over band layers of top-k J-lens readout word strings."""
    out = set()
    for layer in rt.layers:
        t = acts[layer][0] @ rt._jacobians[layer].T
        n = F.rms_norm(t, (t.shape[-1],))
        lg = F.linear(n.to(lm_head.dtype), lm_head).float()
        for i in lg.topk(k).indices:
            out.add(rt.tokenizer.decode([int(i)]).strip().lower())
    return out


@torch.inference_mode()
def episode(rt, lm_head, prompt, inject, ratio, gen_tokens=40):
    """One steered episode: readout at prompt end, KL vs base, greedy text."""
    model = rt.native_model
    ids = rt.encode_prompt(prompt)
    logits, cache, acts = forward_inject(
        model, ids, inject=inject, ratio=ratio, record_layers=rt.layers
    )
    rec = {"readout": readout_top(rt, lm_head, acts)}
    if inject:
        base_logits, _, _ = forward_inject(model, ids)
        rec["kl_vs_base"] = float(F.kl_div(
            F.log_softmax(logits[0], -1),
            F.log_softmax(base_logits[0], -1),
            log_target=True, reduction="sum",
        ))
    out_ids = []
    cur = logits
    for _ in range(gen_tokens):
        nxt = int(cur.argmax(-1)[0])
        if nxt in rt.eos_token_ids:
            break
        out_ids.append(nxt)
        tok = torch.tensor([[nxt]], device=rt.device)
        cur, cache, _ = forward_inject(model, tok, cache, inject=inject,
                                       ratio=ratio)
    rec["text"] = rt.tokenizer.decode(out_ids)
    return rec
