import argparse
import json
import os
import random

from snas.common import iter_jsonl


def collect_windows(tok, path, window, target):
    out = []
    for obj in iter_jsonl(path):
        ids = tok.encode(obj["content"], add_special_tokens=False)
        if len(ids) >= window:
            out.append(ids[:window])
        if len(out) >= target * 3:
            break
    return out


def split_cal_test(pool, n_cal, n_test, seed):
    rng = random.Random(seed)
    by_domain = {}
    for d in pool:
        by_domain.setdefault(d["domain"], []).append(d["data_id"])
    cal, test = [], []
    for i, domain in enumerate(sorted(by_domain)):
        ids = sorted(by_domain[domain])
        rng.shuffle(ids)
        k_test = n_test // len(by_domain) + (1 if i < n_test % len(by_domain) else 0)
        k_cal = n_cal // len(by_domain) + (1 if i < n_cal % len(by_domain) else 0)
        test.extend(ids[:k_test])
        cal.extend(ids[k_test: k_test + k_cal])
    return {"cal": sorted(cal), "test": sorted(test)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="tokenizer of the model to calibrate")
    ap.add_argument("--total-len", type=int, required=True)
    ap.add_argument("--raw", nargs="+", required=True, help="domain=path.jsonl")
    ap.add_argument("--per-domain", type=int, required=True, help="windows kept per domain")
    ap.add_argument("--n-cal", type=int, required=True)
    ap.add_argument("--n-test", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    rng = random.Random(a.seed)
    pool = []
    for domain, path in sorted(kv.split("=", 1) for kv in a.raw):
        wins = collect_windows(tok, path, a.total_len, a.per_domain)
        rng.shuffle(wins)
        if len(wins) < a.per_domain:
            print(f"warning: {domain} has only {len(wins)} documents >= {a.total_len} tokens")
        for i, ids in enumerate(wins[: a.per_domain], start=1):
            pool.append({"data_id": f"{domain}_{i:05d}", "domain": domain, "input_ids": ids})
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "pool.jsonl"), "w", encoding="utf-8") as f:
        for d in pool:
            f.write(json.dumps(d) + "\n")
    split = split_cal_test(pool, a.n_cal, a.n_test, a.seed)
    json.dump(split, open(os.path.join(a.out, "split.json"), "w"))
    print(f"pool: {len(pool)} docs; cal={len(split['cal'])} test={len(split['test'])} -> {a.out}")


if __name__ == "__main__":
    main()
