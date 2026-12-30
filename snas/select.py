import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import rankdata


def _score_files(parts, nshard):
    if nshard is None:
        return sorted(glob.glob(parts))
    if nshard < 1:
        raise ValueError("--nshard must be positive")
    files = [os.path.join(parts, f"part_{i}.jsonl") for i in range(nshard)]
    config = None
    for i, path in enumerate(files):
        with open(path + ".meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        if meta["shard"] != i or meta.get("size") != os.path.getsize(path):
            raise ValueError(f"incomplete or changed shard: {path}")
        if config is None:
            config = meta["config"]
        if config["nshard"] != nshard or meta["config"] != config:
            raise ValueError(f"inconsistent scoring configuration: {path}")
    return sorted(files)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parts", required=True, help="glob of scores, or run directory with --nshard")
    p.add_argument("--nshard", type=int, help="check and merge exactly this many completed shards")
    p.add_argument("--budget", type=float, default=0.0, help="tokens to select; 0 = only rank")
    p.add_argument("--doc-tokens", default="",
                   help="optional json data_id -> token count used for the budget "
                        "(e.g. counts under the tokenizer of the model to be trained)")
    p.add_argument("--w-v", type=float, default=1.0, help="weight of rank(v)")
    p.add_argument("--out-ids", default="")
    p.add_argument("--out-scores", default="")
    a = p.parse_args()
    for f in (a.out_ids, a.out_scores):
        if f:
            os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True)

    recs, seen = [], set()
    for f in _score_files(a.parts, a.nshard):
        for ln in open(f):
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                if a.nshard is not None:
                    raise
                continue
            if r["data_id"] in seen:
                continue
            seen.add(r["data_id"])
            recs.append(r)
    n = len(recs)
    if not n:
        p.error("no scored documents found; check --parts and the minimum document length")
    g = lambda k: np.array([float(r[k]) for r in recs])
    rk = lambda x: rankdata(x) / n
    s01 = lambda x: (x - x.min()) / max(x.max() - x.min(), 1e-12)

    a_d = s01(g("a_prop")) - 0.5 * s01(g("a_var"))
    s = rk(a_d) + a.w_v * rk(g("v"))
    ntok = np.array([float(r.get("n_tok_full", r["n_tok"])) for r in recs])
    if a.doc_tokens:
        wt = json.load(open(a.doc_tokens))
        ntok = np.array([float(wt.get(r["data_id"], t)) for r, t in zip(recs, ntok)])

    order = np.argsort(-s)
    rep = {"n_doc": n, "pool_tokens": float(ntok.sum())}
    if a.budget > 0:
        cum = np.cumsum(ntok[order])
        m = int(np.searchsorted(cum, a.budget) + 1)
        sel = order[:m]
        rep.update(n_sel=int(m), tok_sel=float(cum[min(m, n) - 1]),
                   mean_len_sel=float(ntok[sel].mean()))
        if a.out_ids:
            json.dump([recs[i]["data_id"] for i in sel], open(a.out_ids, "w"))
    if a.out_scores:
        with open(a.out_scores, "w") as fo:
            for i in order:
                fo.write(json.dumps({"data_id": recs[i]["data_id"], "score": float(s[i]),
                                     "n_tok": int(ntok[i])}) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
