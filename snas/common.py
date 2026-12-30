import json
import os

import numpy as np
import torch

LOGIT_CHUNK = 2048


def iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def balanced_head(split_ids, n):
    doms = {}
    for x in split_ids:
        doms.setdefault(x.rsplit("_", 1)[0], []).append(x)
    keys = sorted(doms)
    per = n // len(keys)
    out = []
    for i, k in enumerate(keys):
        take = per + (1 if i < n - per * len(keys) else 0)
        out += doms[k][:take]
    return out


def load_split_docs(pool_dir, split, n=None):
    ids = json.load(open(os.path.join(pool_dir, "split.json")))[split]
    want = set(balanced_head(ids, n) if n else ids)
    docs = [d for d in iter_jsonl(os.path.join(pool_dir, "pool.jsonl")) if d["data_id"] in want]
    docs.sort(key=lambda d: d["data_id"])
    return docs


def yarn_config(model_path, target_len):
    from transformers import AutoConfig

    mc = AutoConfig.from_pretrained(model_path)
    if getattr(mc, "model_type", "") == "qwen3_5":
        return mc, False, "qwen3_5: native context, no YaRN"
    native = int(mc.max_position_embeddings)
    rs = getattr(mc, "rope_scaling", None) or {}
    if rs.get("rope_type", rs.get("type", "default")) != "default":
        return mc, False, f"rope_scaling={rs} already set (native {native}); unchanged"
    if native >= target_len:
        return mc, False, f"native {native} >= {target_len}; no YaRN"
    factor = float(target_len) / native
    yarn = {"rope_type": "yarn", "factor": factor, "original_max_position_embeddings": native}
    if isinstance(getattr(mc, "rope_parameters", None), dict):
        mc.rope_parameters = {**mc.rope_parameters, **yarn}
    else:
        mc.rope_scaling = yarn
    mc.max_position_embeddings = int(target_len)
    return mc, True, f"YaRN injected: {native} -> {target_len} (factor={factor:g})"


def _patch_packed_mask():
    try:
        import transformers.masking_utils as mu
    except Exception:
        return
    orig = getattr(mu, "find_packed_sequence_indices", None)
    if orig is None or getattr(orig, "_snas_patched", False):
        return

    def fixed(position_ids):
        r = orig(position_ids)
        if r is not None and bool((r[:, -1] == 0).all()):
            return None
        return r

    fixed._snas_patched = True
    mu.find_packed_sequence_indices = fixed


def _dtype_kw(dtype):
    import transformers
    from packaging import version
    dt = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    new = version.parse(transformers.__version__) >= version.parse("4.56.0")
    return {"dtype": dt} if new else {"torch_dtype": dt}


def load_model(model_path, total_len=None, dtype="bfloat16", device="cuda:0", causal_lm=False):
    from transformers import AutoConfig, AutoModelForCausalLM

    _patch_packed_mask()
    kw = dict(attn_implementation="sdpa", device_map=device, **_dtype_kw(dtype))
    if not causal_lm and getattr(AutoConfig.from_pretrained(model_path), "model_type", "") == "qwen3_5":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
        return Qwen3_5ForConditionalGeneration.from_pretrained(model_path, **kw).eval()
    if total_len:
        mc, injected, msg = yarn_config(model_path, total_len)
        print(f"[model] {msg}", flush=True)
        if injected:
            kw["config"] = mc
    return AutoModelForCausalLM.from_pretrained(model_path, **kw).eval()


def text_model(model):
    if getattr(model.config, "model_type", "") == "qwen3_5":
        return model.model.language_model
    return model.model


def canonical_doc(tok, input_ids, total_len, n_chars=None):
    text = tok.decode(input_ids)
    if n_chars is not None:
        text = text[:n_chars]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"][:total_len]
    offs = enc["offset_mapping"][:len(ids)]
    n = min(len(ids), len(input_ids))
    keep = float(np.mean([ids[i] == input_ids[i] for i in range(n)])) if n else 0.0
    text = text[: offs[-1][1]] if offs else ""
    return text, ids, offs, keep


def fit_chars(text, tok, max_len):
    enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
    if len(enc["input_ids"]) <= max_len:
        return None
    return int(enc["offset_mapping"][max_len - 1][1])


def map_by_offsets(offsets, intervals):
    res, i, j = [], 0, 0
    while i < len(offsets) and j < len(intervals):
        a0, a1 = offsets[i]
        b0, b1 = intervals[j]
        if a0 >= b0 and a1 <= b1:
            res.append(i)
            i += 1
        elif a0 < b0:
            i += 1
        else:
            j += 1
    return res


@torch.no_grad()
def per_token_nll(model, ids, lo, hi):
    hs = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    out = torch.empty(hi - lo, dtype=torch.float32, device=ids.device)
    lossf = torch.nn.CrossEntropyLoss(reduction="none")
    for s in range(lo, hi, LOGIT_CHUNK):
        e = min(s + LOGIT_CHUNK, hi)
        logits = model.lm_head(hs[s - 1: e - 1]).float()
        out[s - lo: e - lo] = lossf(logits, ids[0, s:e])
        del logits
    del hs
    return out
