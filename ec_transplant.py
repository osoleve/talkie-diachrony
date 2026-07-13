"""E-C: Rotation-mediated diachronic steering transplant.

prep: rebuild both dictionaries, fit per-layer Procrustes R (same split/seed
as E-A), save per test word and band layer:
  own      — web model's own unit steering vector
  rotated  — vintage vector mapped through R into web steering space
  residual — component of `rotated` orthogonal to `own` (pure 1930-sense part)
  random   — fixed random unit vector (per layer, shared across words)

run: load the web model, inject each direction additively at the final
position of every forward step (prefill last token + each decode step) across
the band layers, scaled to `ratio` x the current residual norm. Record
next-token KL vs baseline, J-lens readout at the injected prompt position,
sense-set hits in readout and in greedy continuations, plus sampled text.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

BASE = Path.home() / "mechinterp-play"
sys.path.insert(0, str(BASE))

OUT_DIR = BASE / "diachrony/artifacts/ec_20260712"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LENS_DIR = BASE / "artifacts/talkie_jlens_pre1931_bridge_20260709"

SEED = 1930
FIT_FRACTION = 0.75
RATIOS = (0.03, 0.08, 0.15)
GEN_TOKENS = 40

WORDS = ("atomic", "gambling", "grid", "odds")
FRAME = "He thought for a long while about the {}"
SENSE_SETS = {
    "atomic": {
        "vintage": ["weight", "weights", "chemistry", "element", "elements",
                    "molecule", "molecules", "hydrogen", "oxygen"],
        "web": ["bomb", "bombs", "blast", "war", "weapon", "weapons",
                "explosion", "nuclear", "radiation"],
    },
    "gambling": {
        "vintage": ["immoral", "vice", "police", "raid", "arrested", "sin",
                    "wicked", "evil", "law"],
        "web": ["casino", "casinos", "poker", "slots", "online", "industry",
                "addiction", "sports", "apps"],
    },
    "grid": {
        "vintage": ["iron", "irons", "football", "cage", "bars", "stove"],
        "web": ["power", "electricity", "array", "data", "energy",
                "blackout", "solar"],
    },
    "odds": {
        "vintage": ["handicap", "obstacles", "disadvantage", "against",
                    "struggle", "queer"],
        "web": ["probability", "statistics", "betting", "prospects",
                "likelihood", "percent"],
    },
}


def prep() -> None:
    from ea_dictionary_geometry import (
        VINTAGE_SNAP, WEB_SNAP, clean_word_tokens, load_jacobians,
        load_unembedding, procrustes,
    )

    dev = "cuda"
    vv = clean_word_tokens(VINTAGE_SNAP / "vocab.txt")
    wv = clean_word_tokens(WEB_SNAP / "vocab.txt")
    shared = sorted(set(vv) & set(wv))
    words = [t.decode("utf-8", "replace").strip() for t in shared]
    index = {w: i for i, w in enumerate(words)}
    for w in WORDS:
        assert w in index, f"{w} not a shared token"

    vid = torch.tensor([vv[t] for t in shared])
    wid = torch.tensor([wv[t] for t in shared])
    u_v = load_unembedding(VINTAGE_SNAP / "final.ckpt").index_select(0, vid).to(dev)
    u_w = load_unembedding(WEB_SNAP / "base.ckpt").index_select(0, wid).to(dev)
    j_v = load_jacobians(LENS_DIR / "talkie-1930-13b-base/jacobian_lens.pt")
    j_w = load_jacobians(LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt")
    layers = sorted(j_v)

    gen = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(len(shared), generator=gen)
    fit_idx = perm[: int(len(shared) * FIT_FRACTION)].to(dev)

    payload = {"layers": layers, "cos_rot_own": {}, "vectors": {}}
    rng = torch.Generator(device="cpu").manual_seed(7)
    for layer in layers:
        v_dict = F.normalize(u_v @ j_v[layer].to(dev), dim=1)
        w_dict = F.normalize(u_w @ j_w[layer].to(dev), dim=1)
        r = procrustes(v_dict[fit_idx], w_dict[fit_idx])
        rand = F.normalize(torch.randn(v_dict.shape[1], generator=rng), dim=0)
        for word in WORDS:
            i = index[word]
            own = w_dict[i]
            rotated = F.normalize(v_dict[i] @ r, dim=0)
            residual = F.normalize(rotated - (rotated @ own) * own, dim=0)
            payload["vectors"].setdefault(word, {})[layer] = {
                "own": own.cpu(), "rotated": rotated.cpu(),
                "residual": residual.cpu(), "random": rand,
            }
            payload["cos_rot_own"].setdefault(word, {})[layer] = float(
                rotated @ own
            )
        del v_dict, w_dict
    torch.save(payload, OUT_DIR / "steering_vectors.pt")
    print(json.dumps(payload["cos_rot_own"], indent=1))


def run() -> None:
    from talkie_lens_ui.runtime import TalkieJLensRuntime
    from talkie_lens_ui.runtime import forward_with_cache as _fwd_plain
    from talkie.model import apply_rotary_emb  # noqa: F401  (parity check)

    payload = torch.load(OUT_DIR / "steering_vectors.pt", weights_only=False)
    layers = payload["layers"]
    rt = TalkieJLensRuntime.load(
        "talkie-web-13b-base", LENS_DIR / "talkie-web-13b-base/jacobian_lens.pt"
    )
    model = rt.native_model
    lm_head = model.lm_head_gain(model.lm_head)

    def forward_inject(input_ids, cache=None, inject=None, ratio=1.0,
                       record=False):
        """forward_with_cache with additive steering at the final position."""
        import talkie_lens_ui.runtime as R

        if inject is None:
            return _fwd_plain(model, input_ids, cache,
                              record_layers=rt.layers if record else ())
        # Reimplement via hook-free copy: monkeypatching would race the
        # server, so we walk blocks manually mirroring forward_with_cache.
        x = model.embed(input_ids)
        x = F.rms_norm(x, (x.shape[-1],))
        emb_res = x
        b, s = input_ids.shape
        past = 0 if cache is None else int(cache[0][0].shape[1])
        cos_sin = (model.cos[:, past:past + s], model.sin[:, past:past + s])
        new_cache, acts = [], {}
        from talkie.model import apply_rotary_emb as rope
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
            if record and li in rt.layers:
                acts[li] = x[:, -1].float()
        final = F.rms_norm(x[:, -1], (x.shape[-1],))
        logits = F.linear(final, model.lm_head_gain(model.lm_head)).float()
        return logits, tuple(new_cache), acts

    def readout_top(acts, k=100):
        out = set()
        for layer in rt.layers:
            t = acts[layer][0] @ rt._jacobians[layer].T
            n = F.rms_norm(t, (t.shape[-1],))
            lg = F.linear(n.to(lm_head.dtype), lm_head).float()
            for i in lg.topk(k).indices:
                out.add(rt.tokenizer.decode([int(i)]).strip().lower())
        return out

    def sense_hits(tokens, word):
        return {
            era: sorted(t for t in SENSE_SETS[word][era] if t in tokens)
            for era in ("vintage", "web")
        }

    @torch.inference_mode()
    def episode(word, condition, ratio, sample_seed=None):
        prompt = FRAME.format(word)
        ids = rt.encode_prompt(prompt)
        inject = (
            None if condition == "none"
            else {l: payload["vectors"][word][l][condition] for l in layers}
        )
        logits, cache, acts = forward_inject(
            ids, inject=inject, ratio=ratio, record=True
        )
        rec = {"readout": sense_hits(readout_top(acts), word)}
        if condition == "none":
            rec["next_logprobs"] = F.log_softmax(logits[0], -1).cpu()
        else:
            base_logits, _, _ = forward_inject(ids, inject=None, record=True)
            rec["kl_vs_base"] = float(F.kl_div(
                F.log_softmax(logits[0], -1),
                F.log_softmax(base_logits[0] if base_logits.dim() > 1
                              else base_logits, -1),
                log_target=True, reduction="sum",
            ))
        gen_rng = (torch.Generator(device="cuda").manual_seed(sample_seed)
                   if sample_seed is not None else None)
        out_ids = []
        cur_logits = logits
        for _ in range(GEN_TOKENS):
            if gen_rng is None:
                nxt = int(cur_logits.argmax(-1)[0])
            else:
                p = F.softmax(cur_logits[0] / 0.8, -1)
                nxt = int(torch.multinomial(p, 1, generator=gen_rng))
            if nxt in rt.eos_token_ids:
                break
            out_ids.append(nxt)
            tok = torch.tensor([[nxt]], device=rt.device)
            cur_logits, cache, _ = forward_inject(
                tok, cache, inject=inject, ratio=ratio
            )
        text = rt.tokenizer.decode(out_ids)
        rec["text"] = text
        gen_words = {w.strip(".,;!?'\"").lower() for w in text.split()}
        rec["gen_hits"] = sense_hits(gen_words, word)
        return rec

    results = {}
    for word in WORDS:
        results[word] = {"none": episode(word, "none", 0.0)}
        results[word]["none"].pop("next_logprobs", None)
        for condition in ("own", "rotated", "residual", "random"):
            for ratio in RATIOS:
                key = f"{condition}@{ratio}"
                results[word][key] = episode(word, condition, ratio)
                r = results[word][key]
                print(f"{word:9s} {key:14s} KL={r.get('kl_vs_base', 0):7.3f} "
                      f"gen_v={len(r['gen_hits']['vintage'])} "
                      f"gen_w={len(r['gen_hits']['web'])} "
                      f"ro_v={len(r['readout']['vintage'])} "
                      f"ro_w={len(r['readout']['web'])}", flush=True)
        # flavor samples at the middle ratio for the interesting conditions
        for condition in ("rotated", "residual"):
            for seed in (1, 2):
                results[word][f"{condition}@0.08/s{seed}"] = episode(
                    word, condition, 0.08, sample_seed=seed
                )
    (OUT_DIR / "transplant_results.json").write_text(
        json.dumps(results, indent=1, default=str)
    )
    print("wrote transplant_results.json")


if __name__ == "__main__":
    {"prep": prep, "run": run}[sys.argv[1]]()
