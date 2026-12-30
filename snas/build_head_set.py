import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enrich-root", required=True, help="holds <tier>/<split>/merged.npz")
    ap.add_argument("--split", default="cal")
    ap.add_argument("--tiers", default="32768,65536,131072")
    ap.add_argument("--kappa", type=int, default=50)
    ap.add_argument("--model-name", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tiers = [t.strip() for t in a.tiers.split(",") if t.strip()]
    order, ndoc, nph = {}, {}, None
    for t in tiers:
        z = np.load(os.path.join(a.enrich_root, t, a.split, "merged.npz"), allow_pickle=True)
        order[t] = np.argsort(-z["enrich"].mean(0))
        ndoc[t] = int(z["enrich"].shape[0])
        nph = int(z["n_heads_per_layer"])

    topk = {t: set(order[t][:a.kappa].tolist()) for t in tiers}
    inter = set.intersection(*topk.values())
    idx = [int(i) for i in order[tiers[0]] if i in inter]
    out = {
        "model": a.model_name,
        "idx": idx,
        "labels": [f"L{i // nph:02d}H{i % nph:02d}" for i in idx],
        "n_heads_per_layer": nph,
        "kappa": a.kappa, "tiers": tiers, "n_docs": ndoc,
        "pairwise_topk_overlap": {f"{tiers[i]}&{tiers[j]}": len(topk[tiers[i]] & topk[tiers[j]])
                                  for i in range(len(tiers)) for j in range(i + 1, len(tiers))},
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"H_M -> {a.out}  |H_M|={len(idx)}  kappa={a.kappa}  tiers={tiers}")


if __name__ == "__main__":
    main()
