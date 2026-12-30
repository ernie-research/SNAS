import argparse
import json
import os

import numpy as np
import torch

from snas.common import (canonical_doc, fit_chars, iter_jsonl, load_model, load_split_docs,
                         map_by_offsets, per_token_nll)

EXACT_TOK_BUDGET = 32768


@torch.no_grad()
def nll_exact(model, ids, positions, L):
    out = np.full(len(positions), np.nan, dtype=np.float32)
    lossf = torch.nn.CrossEntropyLoss(reduction="none")
    bs = max(1, EXACT_TOK_BUDGET // (L + 1))
    for s in range(0, len(positions), bs):
        idx = [i for i in range(s, min(s + bs, len(positions))) if positions[i] - L >= 0]
        if not idx:
            continue
        seg = torch.cat([ids[:, positions[i] - L: positions[i] + 1] for i in idx], 0)
        hs = model.model(input_ids=seg, use_cache=False).last_hidden_state
        logits = model.lm_head(hs[:, -2, :]).float()
        v = lossf(logits, seg[:, -1]).float().cpu().numpy()
        for j, i in enumerate(idx):
            out[i] = v[j]
        del hs, logits
    return out


def label_bands(curve, levels, ref_level, alpha, beta, min_drop):
    ri = levels.index(ref_level)
    out = []
    for i in range(curve.shape[0]):
        c = curve[i]
        if np.isnan(c[ri]) or np.isnan(c[-1]):
            out.append(None); continue
        if not (c[ri] - c[-1] > alpha and c[-1] < beta):
            out.append(None); continue
        drops, bands = [], []
        for k in range(ri, len(levels)):
            nxt = c[k + 1] if k + 1 < len(levels) else c[-1]
            if np.isnan(c[k]) or np.isnan(nxt):
                continue
            drops.append(float(c[k] - nxt))
            bands.append((levels[k], levels[k + 1] if k + 1 < len(levels) else 0))
        if not drops:
            out.append(None); continue
        j = int(np.argmax(drops))
        out.append({
            "band_lo": bands[j][0], "band_hi": bands[j][1],
            "max_drop": round(drops[j], 4), "total_drop": round(float(c[ri] - c[-1]), 4),
            "drops": [round(float(x), 4) for x in drops],
            "nll_full": round(float(c[-1]), 4), "exact": 1,
            "band": j if drops[j] >= min_drop else -1,
        })
    return out


def find_targets(model, eids, levels, args, rng):
    L_total = eids.shape[1]
    ri = levels.index(args.ref_level)
    band_levels = levels[ri:]
    pos_all = np.arange(args.p_min, L_total)
    full = per_token_nll(model, eids, args.p_min, L_total).float().cpu().numpy()
    ref = np.full(len(pos_all), np.nan, np.float32)
    start = args.p_min - args.ref_level
    while start + args.ref_level < L_total:
        w = min(args.stride, L_total - start - args.ref_level)
        seg = eids[:, start: start + args.ref_level + w]
        v = per_token_nll(model, seg, args.ref_level, args.ref_level + w)
        i0 = start + args.ref_level - args.p_min
        ref[i0: i0 + w] = v.float().cpu().numpy()
        start += args.stride
    cand = np.flatnonzero((ref - full > args.alpha - args.slack) & (full < args.beta))
    n_cand = int(cand.size)
    if n_cand > args.n_key:
        cand = np.sort(rng.choice(cand, args.n_key, replace=False))
    ep = [int(pos_all[i]) for i in cand]
    curve = np.full((len(ep), len(band_levels) + 1), np.nan, np.float32)
    curve[:, -1] = full[cand]
    for k, L in enumerate(band_levels):
        curve[:, k] = nll_exact(model, eids, ep, L)
    lab = label_bands(curve, band_levels, args.ref_level, args.alpha, args.beta, args.min_drop)
    rows = []
    for p, r in zip(ep, lab):
        if r is None:
            continue
        r["pos"] = p
        rows.append(r)
    return pos_all, rows, n_cand


def process_doc(model, tok, d, levels, args, rng, max_eval):
    text, aids, aoffs, keep = canonical_doc(tok, d["input_ids"], args.total_len)
    n_chars = fit_chars(text, tok, max_eval)
    if n_chars is not None:
        text, aids, aoffs, keep = canonical_doc(tok, d["input_ids"], args.total_len, n_chars=n_chars)
    enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
    eids = torch.tensor([enc["input_ids"]], device=model.device)
    pos, rows, n_cand = find_targets(model, eids, levels, args, rng)
    eoff = enc["offset_mapping"]
    for r in rows:
        r["apos"] = map_by_offsets(aoffs, [list(eoff[r["pos"]])])
    return {"data_id": d["data_id"], "domain": d["domain"], "n_chars": n_chars,
            "n_eval_tok": int(eids.shape[1]), "n_analyzed_tok": len(aids),
            "keep_rate": round(keep, 4), "p_min": args.p_min, "exact": 1,
            "n_cand": int(n_cand), "n_scored": int(len(pos)), "n_key": len(rows), "keys": rows}


def merge(outdir, levels, ref_level):
    rows = []
    for fn in sorted(os.listdir(outdir)):
        if fn.startswith("shard") and fn.endswith(".jsonl"):
            rows += list(iter_jsonl(os.path.join(outdir, fn)))
    if not rows:
        print("no rows"); return
    ri = levels.index(ref_level)
    names = [f"{levels[k] // 1024}k-{levels[k + 1] // 1024}k" for k in range(ri, len(levels) - 1)]
    names.append(f">{levels[-1] // 1024}k")
    tot = np.zeros(len(names)); unloc = 0; nkey = 0; nscored = 0
    for r in rows:
        nkey += r["n_key"]; nscored += r["n_scored"]
        for k in r["keys"]:
            if k["band"] < 0:
                unloc += 1
            else:
                tot[k["band"]] += 1
    print(f"docs={len(rows)}  scored positions={nscored}  targets={nkey}")
    for n, c in zip(names, tot):
        print(f"  band {n:<8} {int(c):>7}  {c / max(tot.sum(), 1) * 100:5.1f}%")
    print(f"  no clear band {unloc:>7}  {unloc / max(nkey, 1) * 100:5.1f}%")
    out = os.path.join(outdir, "merged.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="scoring model to calibrate (also the likelihood judge)")
    ap.add_argument("--pool", help="calibration pool dir with pool.jsonl and split.json")
    ap.add_argument("--total-len", type=int, help="tier length (32768 / 65536 / 131072)")
    ap.add_argument("--split", default="cal", choices=["cal", "test"])
    ap.add_argument("--n", type=int, default=402, help="documents taken from the split (domain-balanced)")
    ap.add_argument("--levels", default="4096,8192,16384,32768", help="context ladder L_0..L_K")
    ap.add_argument("--ref-level", type=int, default=4096, help="short context L_s")
    ap.add_argument("--p-min", type=int, default=16384, help="only score targets at positions >= p_min")
    ap.add_argument("--stride", type=int, default=512, help="sliding-window stride of the screening pass")
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--min-drop", type=float, default=1.0, help="minimum largest per-band NLL drop (nats)")
    ap.add_argument("--n-key", type=int, default=48, help="targets per document")
    ap.add_argument("--slack", type=float, default=0.25, help="alpha is loosened by this much when screening")
    ap.add_argument("--max-eval-len", type=int, default=0, help="0 = model max_position_embeddings")
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    outdir = os.path.join(args.out_dir, args.split)
    os.makedirs(outdir, exist_ok=True)
    levels = [int(x) for x in args.levels.split(",")]
    if args.merge:
        return merge(outdir, levels, args.ref_level)

    from transformers import AutoTokenizer

    docs = load_split_docs(args.pool, args.split, args.n)[args.shard:: args.num_shards]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = load_model(args.model, args.total_len, device=args.device, causal_lm=True)
    max_eval = args.max_eval_len or int(model.config.max_position_embeddings)
    print(f"[shard {args.shard}] {len(docs)} docs; levels={levels} p_min={args.p_min} "
          f"window={max_eval}", flush=True)

    rng = np.random.default_rng(args.seed + args.shard)
    done = set()
    for fn in sorted(os.listdir(outdir)):
        if fn.startswith("shard") and fn.endswith(".jsonl"):
            done |= {r["data_id"] for r in iter_jsonl(os.path.join(outdir, fn))}
    with open(os.path.join(outdir, f"shard{args.shard}.jsonl"), "a", encoding="utf-8") as fout:
        for i, d in enumerate(docs):
            if d["data_id"] in done:
                continue
            rec = process_doc(model, tok, d, levels, args, rng, max_eval)
            fout.write(json.dumps(rec) + "\n"); fout.flush()
            if i % 2 == 0:
                print(f"[{i}/{len(docs)}] {d['data_id']} targets={rec['n_key']}", flush=True)


if __name__ == "__main__":
    main()
