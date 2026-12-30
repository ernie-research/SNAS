import argparse
import collections
import fcntl
import glob
import hashlib
import json
import multiprocessing as mp
import os

import numpy as np
import torch

from snas.common import load_model

EDGES = [4096, 5793, 8192, 11585, 16384, 23170, 32768, 46341, 65536, 92682, 131072]
BLK = 512


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--heads", required=True, help="head-set json (heads/*.json)")
    p.add_argument("--pool", required=True, help="directory of *.jsonl with data_id and content/text")
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=0, help="global shard index")
    p.add_argument("--nshard", type=int, default=1, help="total number of shards")
    p.add_argument("--seq-len", type=int, default=65536, help="scoring window (first tokens)")
    p.add_argument("--min-len", type=int, default=8192, help="shorter documents are skipped")
    p.add_argument("--n-row", type=int, default=2048, help="query rows")
    p.add_argument("--row-pct", type=float, default=1.0, help="top-%% rows kept per head for v")
    p.add_argument("--head-chunk", type=int, default=4)
    p.add_argument("--row-chunk", type=int, default=128)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--prep-workers", type=int, default=2, help="tokenizer processes (>= 1)")
    p.add_argument("--prefetch", type=int, default=4, help="documents tokenized ahead of the GPU")
    p.add_argument("--fuse", action="store_true",
                   help="Llama only: fuse element-wise ops with torch.compile (bit-identical, ~5%% faster)")
    p.add_argument("--resume", action="store_true", help="continue a shard with matching metadata")
    p.add_argument("--check-resume", action="store_true", help="validate existing shards in --out and exit")
    a = p.parse_args()
    if not 0 <= a.shard < a.nshard:
        p.error("expected 0 <= shard < nshard")
    return a


def load_heads(path):
    return [int(x) for x in json.load(open(path))["idx"]]


def plan_rows(seq, n_row):
    edges = [e for e in EDGES if e < seq] + [seq]
    nrow = min(n_row, max(1, seq - edges[0] - 1))
    return edges, np.linspace(edges[0] + 1, seq - 1, nrow).astype(np.int64)


def fuse_elementwise(model):
    if getattr(model.config, "model_type", "") != "llama":
        print("[fuse] only for Llama models; using eager", flush=True)
        return
    import transformers.models.llama.modeling_llama as m
    eager = (m.LlamaMLP.forward, m.apply_rotary_pos_emb, m.LlamaRMSNorm.forward)
    try:
        import torch._inductor.config as ic
        ic.emulate_precision_casts = True
        act = model.model.layers[0].mlp.act_fn
        silu_mul = torch.compile(lambda g, u: act(g) * u, dynamic=True)
        norm_tail = torch.compile(
            lambda h, var, w, eps: w * (h.to(torch.float32) * torch.rsqrt(var + eps)).to(h.dtype), dynamic=True)

        def mlp_forward(self, x):
            return self.down_proj(silu_mul(self.gate_proj(x), self.up_proj(x)))

        def rms_forward(self, h):
            return norm_tail(h, h.to(torch.float32).pow(2).mean(-1, keepdim=True), self.weight,
                             self.variance_epsilon)

        m.LlamaMLP.forward, m.LlamaRMSNorm.forward = mlp_forward, rms_forward
        m.apply_rotary_pos_emb = torch.compile(eager[1], dynamic=True)
        layer, dev, cfg = model.model.layers[0], model.device, model.config
        x = (torch.randn(1, 777, cfg.hidden_size, device=dev) * 0.3).to(model.dtype)
        cos, sin = model.model.rotary_emb(x, torch.arange(777, device=dev).unsqueeze(0))
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        q = torch.randn(1, 4, 777, hd, device=dev).to(model.dtype)
        with torch.no_grad():
            pairs = [(eager[0](layer.mlp, x), layer.mlp(x)),
                     (eager[2](layer.input_layernorm, x), layer.input_layernorm(x))]
            pairs += list(zip(eager[1](q, q, cos, sin), m.apply_rotary_pos_emb(q, q, cos, sin)))
        if not all(torch.equal(u, w) for u, w in pairs):
            raise RuntimeError("fused output differs from eager")
        print("[fuse] element-wise fusion enabled", flush=True)
    except Exception as e:
        m.LlamaMLP.forward, m.apply_rotary_pos_emb, m.LlamaRMSNorm.forward = eager
        print(f"[fuse] not used, eager instead: {str(e)[:200]}", flush=True)


class _StopForward(Exception):
    pass


class Scorer:
    def __init__(self, model, heads, a):
        self.model, self.a = model, a
        cfg = model.config
        self.is_qwen35 = getattr(cfg, "model_type", "") == "qwen3_5"
        if self.is_qwen35:
            tcfg = cfg.text_config
            self.model_root = model.model.language_model
            self.nh = tcfg.num_attention_heads
            self.nkv = tcfg.num_key_value_heads
            self.hd = getattr(tcfg, "head_dim", tcfg.hidden_size // tcfg.num_attention_heads)
            import transformers.models.qwen3_5.modeling_qwen3_5 as m
            self.rope = m.apply_rotary_pos_emb
        else:
            self.model_root = model.model
            self.nh = cfg.num_attention_heads
            self.nkv = getattr(cfg, "num_key_value_heads", self.nh)
            self.hd = getattr(cfg, "head_dim", cfg.hidden_size // self.nh)
            import transformers.models.llama.modeling_llama as m
            self.rope = m.apply_rotary_pos_emb
        self.hids = sorted(int(h) for h in heads)
        self.slot = {h: i for i, h in enumerate(self.hids)}
        self.by_layer = {}
        for h in self.hids:
            self.by_layer.setdefault(h // self.nh, []).append(h % self.nh)
        self.max_layer = max(self.by_layer)
        self._groups = {}
        for L in sorted(self.by_layer):
            attn = self.model_root.layers[L].self_attn
            attn.register_forward_pre_hook(self._hook(L, attn), with_kwargs=True)

    def _hook(self, L, attn):
        def fn(mod, args, kwargs):
            hs = kwargs.get("hidden_states", args[0] if args else None)
            with torch.no_grad():
                self._layer(L, attn, hs, kwargs.get("position_embeddings"))
            if L == self.max_layer:
                raise _StopForward
            return None
        return fn

    def _proj(self, attn, hs, pn, nn_, n):
        x = getattr(attn, pn)(hs)
        if pn == "q_proj" and getattr(attn.q_proj, "out_features", 0) == n * self.hd * 2:
            x = x.view(hs.shape[0], hs.shape[1], n, self.hd * 2)[..., :self.hd]
        else:
            x = x.view(hs.shape[0], hs.shape[1], n, self.hd)
        norm = getattr(attn, nn_, None) if nn_ else None
        if norm is not None:
            x = norm(x)
        return x.transpose(1, 2)

    def _head_groups(self, L, dev):
        if L not in self._groups:
            hs = self.by_layer[L]
            self._groups[L] = [
                (torch.tensor(hh, device=dev), torch.tensor([h * self.nkv // self.nh for h in hh], device=dev),
                 torch.tensor([self.slot[L * self.nh + h] for h in hh], device=dev))
                for hh in (hs[i: i + self.a.head_chunk] for i in range(0, len(hs), self.a.head_chunk))]
        return self._groups[L]

    def _chunks(self, seq, dev):
        rows = self.rows.numpy()
        kidx = torch.arange(seq, device=dev)
        edges = torch.tensor(self.edges, device=dev)
        nb = len(self.edges) - 1
        msz = 3 * (seq // 4)
        qst = seq - msz
        out = []
        for rs in range(0, len(rows), self.a.row_chunk):
            r = rows[rs: rs + self.a.row_chunk]
            rp = torch.from_numpy(r).to(dev)
            dist = rp.unsqueeze(1) - kidx.unsqueeze(0)
            bid = torch.bucketize(dist, edges, right=False) - 1
            valid = (dist >= self.edges[0]) & (bid >= 0) & (bid < nb)
            c = dict(rs=rs, rp=rp, nr=len(r), causal=dist < 0, valid=valid, bands=[], l0=None)
            for b in range(nb):
                lo, hi = max(0, int(r[0]) - self.edges[b + 1]), min(seq, int(r[-1]) - self.edges[b])
                if hi > lo:
                    c["bands"].append((lo, hi, ((bid[:, lo:hi] == b) & valid[:, lo:hi]).unsqueeze(0)))
            tail = np.nonzero(r >= qst)[0]
            if len(tail):
                c["l0"] = int(tail[0])
                c["lkeep"] = kidx[:msz].unsqueeze(0) <= (rp[c["l0"]:] - qst).unsqueeze(1)
            out.append(c)
            del dist, bid
        return out

    def _layer(self, L, attn, hs, pos_emb):
        seq, dev = hs.shape[1], hs.device
        if pos_emb is None:
            pid = torch.arange(seq, device=dev).unsqueeze(0)
            cos, sin = self.model_root.rotary_emb(hs, pid)
        else:
            cos, sin = pos_emb
        k = self._proj(attn, hs, "k_proj", "k_norm", self.nkv)
        v = self._proj(attn, hs, "v_proj", None, self.nkv)[0]
        _, k = self.rope(k, k, cos, sin)
        k = k[0]
        scaling = getattr(attn, "scaling", self.hd ** -0.5)
        msz = 3 * (seq // 4)
        groups = [(hh, sl, k.index_select(0, kvh).float().transpose(-2, -1), v.index_select(0, kvh).float())
                  for hh, kvh, sl in self._head_groups(L, dev)]
        del k, v
        for c in self.chunks:
            rs, rp, nr = c["rs"], c["rp"], c["nr"]
            q = self._proj(attn, hs[:, rp, :], "q_proj", "q_norm", self.nh)
            q, _ = self.rope(q, q, cos[:, rp, :], sin[:, rp, :])
            q = q[0]
            for hh, sl, kT, vh in groups:
                s = torch.matmul(q.index_select(0, hh).float(), kT)
                s.mul_(scaling)
                s.masked_fill_(c["causal"], float("-inf"))
                if c["l0"] is not None:
                    mk = torch.softmax(s[:, c["l0"]:, :msz], -1)
                    mk.mul_(c["lkeep"])
                    self.L1[sl] += mk.sum(dim=(-2, -1)).double()
                    self.L2[sl] += (mk * mk).sum(dim=(-2, -1)).double()
                    del mk
                pr = torch.softmax(s, -1)
                del s
                pf = pr * c["valid"]
                sink = pf[:, :, :BLK].sum(-1) / pf.sum(-1).clamp_min(1e-12)
                del pf
                st = torch.zeros(len(sl), nr, device=dev)
                for lo, hi, mb in c["bands"]:
                    st += torch.matmul(pr[:, :, lo:hi] * mb, vh[:, lo:hi]).norm(dim=-1)
                self.St[sl, rs: rs + nr] = st
                self.Ns[sl, rs: rs + nr] = 1.0 - sink
                del pr, st, sink
            del q
        del groups

    @torch.no_grad()
    def score(self, ids):
        a = self.a
        seq = len(ids)
        self.edges, rows = plan_rows(seq, a.n_row)
        self.rows = torch.from_numpy(rows)
        nh, nrow, dev = len(self.hids), len(rows), self.model.device
        self.St = torch.zeros(nh, nrow, dtype=torch.float32, device=dev)
        self.Ns = torch.zeros(nh, nrow, dtype=torch.float32, device=dev)
        self.L1 = torch.zeros(nh, dtype=torch.float64, device=dev)
        self.L2 = torch.zeros(nh, dtype=torch.float64, device=dev)
        self.chunks = self._chunks(seq, dev)
        x = torch.tensor([list(ids)], device=dev)
        base = self.model_root
        hidden = base.embed_tokens(x)
        pid = torch.arange(seq, device=hidden.device).unsqueeze(0)
        if self.is_qwen35:
            tcfg = self.model.config.text_config
            theta = tcfg.rope_parameters["rope_theta"]
            rdim = int(self.hd * tcfg.rope_parameters.get("partial_rotary_factor", 1.0))
            inv_freq = 1.0 / (theta ** (torch.arange(0, rdim, 2, dtype=torch.float32,
                                                     device=hidden.device) / rdim))
            freqs = torch.outer(torch.arange(seq, dtype=torch.float32, device=hidden.device),
                                inv_freq)
            emb = torch.cat([freqs, freqs], dim=-1)
            pe = (emb.cos().unsqueeze(0).to(hidden.dtype), emb.sin().unsqueeze(0).to(hidden.dtype))
        else:
            pe = base.rotary_emb(hidden, pid) if hasattr(base, "rotary_emb") else None
        try:
            for i, layer in enumerate(base.layers):
                o = layer(hidden, attention_mask=None, position_ids=pid,
                          position_embeddings=pe, use_cache=False)
                hidden = o[0] if isinstance(o, tuple) else o
                if i >= self.max_layer:
                    break
        except _StopForward:
            pass
        del hidden, x
        self.chunks = None
        St, Ns, L1, L2 = (t.cpu().numpy() for t in (self.St, self.Ns, self.L1, self.L2))
        k1 = max(1, int(nrow * a.row_pct / 100.0))
        top = np.sort(St * Ns, 1)[:, -k1:].mean(1)
        msz = 3 * (seq // 4)
        qst = seq - msz
        nused = int((rows >= qst).sum())
        scale = (msz / nused) if nused else 0.0
        s1 = L1 * scale
        s2 = L2 * scale
        nn = float(seq) * float(seq)
        prop = s1 / float(seq)
        varr = (s2 - s1 ** 2 / nn) / (nn - 1.0)
        return {"v": float(top.mean()), "a_prop": float(prop.mean()), "a_var": float(varr.mean()),
                "n_row": nrow}


_TOK = {}


def _init_tokenizer(model_path):
    from transformers import AutoTokenizer
    _TOK["tok"] = AutoTokenizer.from_pretrained(model_path)


def _tokenize(text, seq_len):
    full = _TOK["tok"].encode(text, add_special_tokens=False)
    return full[:seq_len], len(full)


def run_info(a):
    import transformers
    gpu = torch.cuda.get_device_name(a.device) if a.device.startswith("cuda") else "cpu"
    return {"model": a.model, "heads": a.heads, "seq_len": a.seq_len, "torch": torch.__version__,
            "transformers": transformers.__version__, "gpu": gpu}


def _file_signature(paths):
    # Avoid rereading the weights and the entire corpus on every GPU.
    digest = hashlib.sha256()
    for path in paths:
        st = os.stat(path)
        digest.update(json.dumps([path, st.st_size, st.st_mtime_ns]).encode())
    return digest.hexdigest()


def _score_config(a, files, heads):
    config = {k: getattr(a, k) for k in ("seq_len", "min_len", "n_row", "row_pct",
                                         "head_chunk", "row_chunk", "nshard", "fuse")}
    config.update(model=a.model, heads=heads, pool=_file_signature(files), edges=EDGES)
    if os.path.isdir(a.model):
        config["model"] = os.path.realpath(a.model)
        with os.scandir(config["model"]) as entries:
            config["model_files"] = _file_signature(sorted(e.path for e in entries if e.is_file()))
    return config


def _score_shard(a, files, heads, done, fo):
    def docs():
        n = 0
        for f in files:
            for ln in open(f):
                n += 1
                if (n - 1) % a.nshard != a.shard:
                    continue
                d = json.loads(ln)
                if d["data_id"] in done:
                    continue
                yield n, d["data_id"], d.get("content") or d["text"]

    it, queue = docs(), collections.deque()
    ctx = mp.get_context("fork")
    with ctx.Pool(a.prep_workers, initializer=_init_tokenizer, initargs=(a.model,)) as pool:
        model = load_model(a.model, a.seq_len, device=a.device)
        if a.fuse:
            fuse_elementwise(model)
        sc = Scorer(model, heads, a)
        while True:
            while len(queue) < a.prefetch:
                nxt = next(it, None)
                if nxt is None:
                    break
                queue.append((nxt[0], nxt[1], pool.apply_async(_tokenize, (nxt[2], a.seq_len))))
            if not queue:
                break
            n, did, job = queue.popleft()
            ids, n_full = job.get()
            if len(ids) < a.min_len:
                continue
            r = sc.score(ids)
            r.update(data_id=did, n_tok=len(ids), n_tok_full=n_full)
            fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(f"{n} {did} v={r['v']:.5f}", flush=True)


def _read_meta(path, expected):
    with open(path + ".meta.json", encoding="utf-8") as f:
        saved = json.load(f)
    size = saved.pop("size", None)
    if saved != expected:
        raise RuntimeError(f"configuration differs for {path}; use a new output path")
    if size is not None and size != os.path.getsize(path):
        raise RuntimeError(f"completed shard changed: {path}; use a new output path")
    return size


def main():
    a = build_args()
    pool_dir = os.path.realpath(a.pool)
    out_dir = a.out if a.check_resume else os.path.dirname(os.path.abspath(a.out))
    files = sorted(glob.glob(os.path.join(glob.escape(pool_dir), "*.jsonl")))
    if not files or os.path.realpath(out_dir) == pool_dir:
        raise ValueError("use a nonempty JSONL pool and a separate output directory")
    heads = load_heads(a.heads)
    config = _score_config(a, files, heads)
    if a.check_resume:
        found = False
        for i in range(a.nshard):
            path = os.path.join(out_dir, f"part_{i}.jsonl")
            if os.path.exists(path):
                _read_meta(path, {"shard": i, "config": config})
                found = True
        if not found:
            raise RuntimeError(f"no matching shards to resume in {out_dir}; start a fresh run")
        return

    meta = {"shard": a.shard, "config": config}
    meta_path = a.out + ".meta.json"
    os.makedirs(out_dir, exist_ok=True)
    exists = os.path.exists(a.out)
    if exists and not a.resume:
        raise FileExistsError(f"{a.out} exists; use a new path or --resume for the same run")
    if exists != os.path.exists(meta_path):
        raise RuntimeError(f"missing scores or metadata for {a.out}; use a new output path")

    with open(a.out, "r+" if exists else "x+", encoding="utf-8") as fo:
        fcntl.flock(fo, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = set()
        if exists:
            if _read_meta(a.out, meta) is not None:
                print(f"[resume] {a.out} already complete")
                return
            for i, line in enumerate(fo, 1):
                if not line.endswith("\n"):
                    raise ValueError(f"incomplete record at {a.out}:{i}; use a new output path")
                done.add(json.loads(line)["data_id"])
        else:
            with open(meta_path, "x", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
        print(f"[run] {json.dumps(run_info(a))}", flush=True)
        _score_shard(a, files, heads, done, fo)
        # Publish completion only after the last record has been flushed.
        meta["size"] = fo.tell()
        with open(meta_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        os.replace(meta_path + ".tmp", meta_path)


if __name__ == "__main__":
    main()
