import argparse
import os

import numpy as np
import torch

from snas.common import canonical_doc, iter_jsonl, load_model, text_model

EPS = 1e-12


def _rope_fn():
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    except Exception:
        try:
            from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        except Exception:
            from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    return apply_rotary_pos_emb


class BandMass:

    def __init__(self, model, edges, sink=0, head_chunk=8, query_chunk=512):
        self.model = model.eval()
        self.edges, self.sink = list(edges), int(sink)
        self.head_chunk, self.query_chunk = head_chunk, query_chunk
        cfg = model.config
        self.model_root = text_model(model)
        if getattr(cfg, "model_type", "") == "qwen3_5":
            tcfg = cfg.text_config
            self.layer_types = tcfg.layer_types
            full = [i for i, x in enumerate(tcfg.layer_types) if x == "full_attention"]
            self._cnt_layer = full[0] if full else 0
        else:
            tcfg = cfg
            self.layer_types, self._cnt_layer = None, 0
        self.n_layers = tcfg.num_hidden_layers
        self.n_heads = tcfg.num_attention_heads
        self.n_kv_heads = getattr(tcfg, "num_key_value_heads", self.n_heads)
        self.head_dim = getattr(tcfg, "head_dim", None) or tcfg.hidden_size // self.n_heads
        self.kv_of_head = [h // (self.n_heads // self.n_kv_heads) for h in range(self.n_heads)]
        for idx, layer in enumerate(self.model_root.layers):
            if self.layer_types is not None and self.layer_types[idx] != "full_attention":
                continue
            layer.self_attn.register_forward_pre_hook(self._make_hook(idx, layer.self_attn),
                                                      with_kwargs=True)

    @property
    def n_total_heads(self):
        return self.n_layers * self.n_heads

    def _make_hook(self, layer_idx, attn):
        def hook(module, args, kwargs):
            hidden = kwargs.get("hidden_states", args[0] if args else None)
            with torch.no_grad():
                self._compute_layer(layer_idx, attn, hidden, kwargs.get("position_embeddings"))
            return None
        return hook

    def _project(self, attn, hidden, proj_name, norm_name, n_heads):
        x = getattr(attn, proj_name)(hidden)
        if proj_name == "q_proj" and attn.q_proj.out_features == n_heads * self.head_dim * 2:
            x = x.view(hidden.shape[0], hidden.shape[1], n_heads, self.head_dim * 2)[..., :self.head_dim]
        else:
            x = x.view(hidden.shape[0], hidden.shape[1], n_heads, self.head_dim)
        norm = getattr(attn, norm_name, None)
        if norm is not None:
            x = norm(x)
        return x.transpose(1, 2)

    def _compute_layer(self, layer_idx, attn, hidden, pos_emb):
        apply_rotary_pos_emb = _rope_fn()
        b, seq, _ = hidden.shape
        dev = hidden.device
        q_pos_all = self._active_q_pos.to(dev)
        nq = int(q_pos_all.numel())
        k = self._project(attn, hidden, "k_proj", "k_norm", self.n_kv_heads)
        if pos_emb is None:
            pos_ids = torch.arange(seq, device=dev).unsqueeze(0)
            cos, sin = self.model_root.rotary_emb(hidden, pos_ids)
        else:
            cos, sin = pos_emb
        _, k = apply_rotary_pos_emb(k, k, cos, sin)
        scaling = getattr(attn, "scaling", self.head_dim ** -0.5)
        key_idx = torch.arange(seq, device=dev)
        nb = len(self.edges) - 1
        lo_h = layer_idx * self.n_heads
        for qs in range(0, nq, self.query_chunk):
            q_pos = q_pos_all[qs: qs + self.query_chunk]
            q = self._project(attn, hidden[:, q_pos, :], "q_proj", "q_norm", self.n_heads)
            q, _ = apply_rotary_pos_emb(q, q, cos[:, q_pos, :], sin[:, q_pos, :])
            d = q_pos.unsqueeze(1) - key_idx.unsqueeze(0)
            masks = []
            ok = key_idx >= self.sink
            for bi in range(nb):
                m = (d >= self.edges[bi]) & (d < self.edges[bi + 1]) & ok.unsqueeze(0)
                masks.append(m)
                if layer_idx == self._cnt_layer:
                    self._cnt[qs: qs + int(q_pos.numel()), bi] = m.sum(-1).float().cpu().numpy()
            for start in range(0, self.n_heads, self.head_chunk):
                heads = list(range(start, min(start + self.head_chunk, self.n_heads)))
                kv = [self.kv_of_head[h] for h in heads]
                qh = q[0, heads].float()
                kh = k[0, kv].float()
                scores = torch.matmul(qh, kh.transpose(-2, -1)) * scaling
                scores = scores.masked_fill((d <= 0).unsqueeze(0), float("-inf"))
                probs = torch.softmax(scores, dim=-1)
                for bi in range(nb):
                    v = (probs * masks[bi].unsqueeze(0)).sum(-1)
                    self._mass[lo_h + start: lo_h + start + len(heads),
                               qs: qs + int(q_pos.numel()), bi] = v.cpu().numpy()
                del scores, probs
            del masks

    @torch.no_grad()
    def bin_mass(self, input_ids, rows):
        nb = len(self.edges) - 1
        self._mass = np.zeros((self.n_total_heads, len(rows), nb), dtype=np.float32)
        self._cnt = np.zeros((len(rows), nb), dtype=np.float32)
        self._active_q_pos = torch.tensor(list(rows))
        ids = torch.tensor([list(input_ids)], device=self.model.device)
        self.model_root(input_ids=ids, use_cache=False)
        return self._mass, self._cnt


def band_bins(lo, hi, edges):
    hi = hi if hi > 0 else edges[-1]
    return [b for b in range(len(edges) - 1) if edges[b] >= lo and edges[b + 1] <= hi] or \
           [b for b in range(len(edges) - 1) if edges[b] < hi and edges[b + 1] > lo]


def match_sample(cand, kr, lo, hi, n_ctl, nb, rng):
    if cand.size == 0 or not kr:
        return []
    edges = np.linspace(lo, hi, nb + 1)
    kbin = np.clip(np.digitize(kr, edges[1:-1]), 0, nb - 1)
    cbin = np.clip(np.digitize(cand, edges[1:-1]), 0, nb - 1)
    want = np.bincount(kbin, minlength=nb).astype(float)
    want = want / want.sum() * n_ctl
    picked, deficit = [], 0.0
    for b in range(nb):
        sub = cand[cbin == b]
        k = min(int(round(want[b] + deficit)), sub.size)
        deficit += want[b] - k
        if k > 0:
            picked += rng.choice(sub, k, replace=False).tolist()
    if len(picked) < min(n_ctl, cand.size):
        rest = np.setdiff1d(cand, np.asarray(picked, dtype=cand.dtype))
        k = min(n_ctl - len(picked), rest.size)
        if k > 0:
            picked += rng.choice(rest, k, replace=False).tolist()
    return sorted(int(p) for p in picked)


def pick_rows(keys, n_tok, p_min, n_key_max, n_ctl, excl, rng,
              tail_frac=0.0, match_bins=0, balance_bands=False, alpha=0.0):
    if tail_frac > 0:
        p_min = max(p_min, int(round(n_tok * (1.0 - tail_frac))))
    kr, kb = [], []
    for r in keys:
        if r["band"] < 0 or not r["apos"]:
            continue
        if alpha > 0 and r.get("total_drop", 1e9) <= alpha:
            continue
        p = int(r["apos"][-1])
        if not (p_min <= p < n_tok):
            continue
        kr.append(p); kb.append((r["band_lo"], r["band_hi"]))
    if len(kr) > n_key_max:
        if balance_bands:
            grp = {}
            for i, b in enumerate(kb):
                grp.setdefault(b, []).append(i)
            keys_sorted = sorted(grp, key=lambda b: (b[0], b[1] if b[1] > 0 else 1 << 30))
            quota, idx = n_key_max, []
            for j, b in enumerate(keys_sorted):
                take = min(len(grp[b]), int(round(quota / (len(keys_sorted) - j))))
                idx += rng.choice(grp[b], take, replace=False).tolist()
                quota -= take
            if quota > 0:
                rest = [i for i in range(len(kr)) if i not in set(idx)]
                idx += rng.choice(rest, min(quota, len(rest)), replace=False).tolist()
            idx = sorted(int(i) for i in idx)
        else:
            idx = sorted(rng.choice(len(kr), n_key_max, replace=False))
        kr = [kr[i] for i in idx]; kb = [kb[i] for i in idx]
    banned = np.zeros(n_tok, dtype=bool)
    for r in keys:
        for p in r["apos"]:
            banned[max(0, p - excl): min(n_tok, p + excl + 1)] = True
    cand = np.flatnonzero(~banned)
    cand = cand[cand >= p_min]
    if match_bins > 0:
        ctl = match_sample(cand, kr, p_min, n_tok, n_ctl, match_bins, rng)
    else:
        ctl = sorted(rng.choice(cand, min(n_ctl, cand.size), replace=False).tolist()) \
            if cand.size else []
    return kr, kb, ctl


def doc_enrichment(ex, aids, rec, args, rng):
    kr, kb, ctl = pick_rows(rec["keys"], len(aids), args.p_min, args.n_key, args.n_ctl,
                            args.excl, rng, tail_frac=args.tail_frac, match_bins=args.match_bins,
                            balance_bands=args.balance_bands, alpha=args.alpha)
    if len(kr) < 4 or len(ctl) < 8:
        return None
    mass, cnt = ex.bin_mass(aids, kr + ctl)
    nkr = len(kr)
    profile = mass[:, nkr:, :].sum(1) / np.maximum(cnt[nkr:, :].sum(0), 1.0)
    acc = np.zeros(ex.n_total_heads); n_used = 0
    for r in range(nkr):
        bins = band_bins(kb[r][0], kb[r][1], ex.edges)
        c = cnt[r, bins].sum()
        if c < args.min_band_pos:
            continue
        actual = mass[:, r, bins].sum(1) / c
        exp = (profile[:, bins] * cnt[r, bins]).sum(1) / c
        acc += np.log((actual + EPS) / (exp + EPS))
        n_used += 1
    if n_used < 4:
        return None
    return (acc / n_used).astype(np.float32), n_used


def merge(outdir):
    ids, sc, nk, nph = [], [], [], None
    for fn in sorted(os.listdir(outdir)):
        if not (fn.startswith("shard") and fn.endswith(".npz")):
            continue
        d = np.load(os.path.join(outdir, fn), allow_pickle=True)
        if len(d["ids"]) == 0:
            continue
        ids += list(d["ids"]); sc.append(d["enrich"]); nk += list(d["n_key"])
        nph = int(d["n_heads_per_layer"])
    if not ids:
        print("no shards"); return
    S = np.concatenate(sc)
    out = os.path.join(outdir, "merged.npz")
    np.savez(out, ids=np.array(ids), enrich=S, n_key=np.array(nk), n_heads_per_layer=nph)
    mean = S.mean(0)
    print(f"docs={len(ids)} targets/doc={np.mean(nk):.1f} heads={S.shape[1]}")
    for h in np.argsort(-mean)[:20]:
        print(f"  L{h // nph:02d}H{h % nph:02d}  E_h={mean[h]:+.4f}  (x{np.exp(mean[h]):.2f})")
    print(f"layer 0 mean={mean[:nph].mean():+.4f} (positional heads stay near 0)")
    print("->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--pool", help="calibration pool dir with pool.jsonl")
    ap.add_argument("--total-len", type=int, help="tier length (32768 / 65536 / 131072)")
    ap.add_argument("--needles-dir", help="find_needles output dir of this tier")
    ap.add_argument("--split", default="cal", choices=["cal", "test"])
    ap.add_argument("--p-min", type=int, default=16384)
    ap.add_argument("--edges", default="", help="distance-bin edges; default doubling from 4096 to total_len")
    ap.add_argument("--n-key", type=int, default=48, help="max target rows per document")
    ap.add_argument("--n-ctl", type=int, default=128, help="control rows per document")
    ap.add_argument("--excl", type=int, default=16, help="control rows avoid +-excl tokens around targets")
    ap.add_argument("--tail-frac", type=float, default=0.5, help="rows come from the last fraction of the document")
    ap.add_argument("--match-bins", type=int, default=8, help="position bins for matching control rows")
    ap.add_argument("--balance-bands", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--alpha", type=float, default=2.0, help="keep targets with total NLL drop > alpha")
    ap.add_argument("--sink", type=int, default=128, help="leading keys excluded as attention sinks")
    ap.add_argument("--min-band-pos", type=int, default=2048, help="min non-sink keys in a target's band")
    ap.add_argument("--head-chunk", type=int, default=8)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    outdir = os.path.join(args.out_dir, args.split)
    os.makedirs(outdir, exist_ok=True)
    if args.merge:
        return merge(outdir)

    from transformers import AutoTokenizer

    if args.edges:
        edges = [int(x) for x in args.edges.split(",")]
    else:
        edges = [4096]
        while edges[-1] < args.total_len:
            edges.append(edges[-1] * 2)
    on = {r["data_id"]: r for r in
          iter_jsonl(os.path.join(args.needles_dir, args.split, "merged.jsonl"))}
    docs = [d for d in iter_jsonl(os.path.join(args.pool, "pool.jsonl")) if d["data_id"] in on]
    docs.sort(key=lambda d: d["data_id"])
    docs = docs[args.shard:: args.num_shards]
    print(f"[shard {args.shard}] {len(docs)} docs, bin edges={edges}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    ex = BandMass(load_model(args.model, args.total_len, device=args.device), edges,
                  sink=args.sink, head_chunk=args.head_chunk)
    rng = np.random.default_rng(args.seed + args.shard)

    path = os.path.join(outdir, f"shard{args.shard}.npz")
    ids, sc, nk = [], [], []
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        ids, sc, nk = list(d["ids"]), list(d["enrich"]), list(d["n_key"])
        print(f"resume: {len(ids)} docs done", flush=True)
    done = set(ids)

    def save():
        np.savez(path, ids=np.array(ids), enrich=np.array(sc), n_key=np.array(nk),
                 n_heads_per_layer=ex.n_heads)

    for i, doc in enumerate(docs):
        if doc["data_id"] in done:
            continue
        rec = on[doc["data_id"]]
        _, aids, _, _ = canonical_doc(tok, doc["input_ids"], args.total_len, n_chars=rec.get("n_chars"))
        res = doc_enrichment(ex, aids, rec, args, rng)
        if res is None:
            print(f"skip {doc['data_id']}: too few target or control rows", flush=True)
            continue
        ids.append(doc["data_id"]); sc.append(res[0]); nk.append(res[1])
        if i % 5 == 0:
            top = int(np.argmax(res[0]))
            print(f"[{i}/{len(docs)}] {doc['data_id']} targets={res[1]} "
                  f"top L{top // ex.n_heads:02d}H{top % ex.n_heads:02d}={res[0][top]:+.3f}", flush=True)
            save()
    save()
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
