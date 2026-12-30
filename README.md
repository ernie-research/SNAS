<div align="center">

<p>
  <img src="docs/assets/logos/readme-brand.png" alt="SNAS · Baidu · ERNIE" width="396">
</p>

<h2>Calibrating Long-Range Attention&nbsp;with Semantic&nbsp;Needles<br>for Long-Context Pretraining Data&nbsp;Selection</h2>

<p><b>ICLR 2027</b> · ERNIE Team, Baidu&nbsp;Inc.</p>

<p>
  <a href="https://ernie-research.github.io/SNAS/"><img src="https://img.shields.io/badge/Project%20Page-SNAS-0E7C6B?style=flat-square&logo=googlechrome&logoColor=white" alt="Project page"></a>
  <a href="https://github.com/ernie-research/SNAS"><img src="https://img.shields.io/badge/GitHub-SNAS-181717?style=flat-square&logo=github&logoColor=white" alt="GitHub"></a>
  <a href="https://arxiv.org/abs/2612.45860"><img src="https://img.shields.io/badge/arXiv-2612.45860-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv:2612.45860"></a>
</p>

</div>

<p align="center">
  <img src="docs/assets/figures/overview.png" alt="The SNAS pipeline: head calibration on semantic needles, document scoring with one forward pass, and document ranking and selection." width="92%">
</p>

SNAS selects long-context pretraining documents in one forward pass per document. On a small calibration corpus, it uses short versus long prediction contrast to find **semantic needles**: natural target tokens whose prediction depends on distant evidence, together with the distance interval that carries that evidence. It then calibrates model-specific attention heads by how much those heads attend to the needle evidence intervals, and scores each document with two signals read from the calibrated heads: distant-attention allocation `a(d)` and retrieved content `v(d)`.

## Highlights

- **One forward pass per document.** Prediction contrast runs only on a small calibration corpus, not on the candidate pool.
- **Calibrated heads, not all heads.** For Llama-3.1-8B, 30 of 1,024 heads survive calibration, 2.9% of all heads.
- **Two complementary signals.** `a(d)` measures how much attention mass a query spends on distant keys; `v(d)` measures what content it retrieves from them.
- **Matches the strongest baseline across settings.** With two scoring models and three domains, SNAS matches or numerically exceeds the strongest baseline in overall score in all six settings.
- **Lower scoring cost.** With the Llama-3.1-8B scorer, SNAS reaches 1.8× LongFilter's corpus-scoring throughput and uses 44% fewer GPU-hours.

## News

- **[2026-12]** SNAS was accepted at ICLR 2027. The [paper is available on arXiv](https://arxiv.org/abs/2612.45860).
- **[2026-12] Faster scoring.** On Llama-3.1-8B, the released scorer achieved a 2.5× speedup over the original paper implementation. Scores matched up to float32 rounding.

## Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.12, PyTorch 2.16.0 (CUDA 13.2) and Transformers 5.3.0. Each GPU loads the full model. In a single-GPU test with Llama-3.1-8B, we observed peak memory use of about 29 GiB for 64K scoring and 47 GiB for calibration up to 128K. Access to the Llama weights requires approval from Meta.

## Quick start

The repository ships the three head sets used in the paper, so you can score a corpus without running calibration. A candidate pool is a directory of `*.jsonl` files with one document per line:

```json
{"data_id": "cc_000123", "content": "Full document text ..."}
```

The text can also be in a `text` field.

```bash
MODEL=/path/to/Llama-3.1-8B \
HEADS=heads/llama3.1-8b.json \
POOL=/path/to/candidates \
OUT=out/cc_llama BUDGET=1.6e9 NGPU=8 \
bash scripts/score_and_select.sh
```

The script runs one scoring shard per GPU (`python3 -m snas.score`) and then `python3 -m snas.select`. Outputs:

| File | Contents |
|---|---|
| `part_*.jsonl` | Per document: `v`, `a_prop`, `a_var`, scored tokens `n_tok`, full length `n_tok_full` |
| `part_*.jsonl.meta.json` | Scoring configuration and completion status for each shard |
| `scores.jsonl` | Documents in descending order of `S(d)` |
| `selected_ids.json` | Selected `data_id`s |

Use a new `OUT` directory for each run. To continue an interrupted run, keep the shard files and their metadata and rerun the same command with `RESUME=1`. The script checks the model, head indices, candidate files, scoring settings and total shard count before resuming. Keep inputs fixed: local files are identified by path, size and modification time, and remote models by name.

For multi-node scoring, set `NNODES` and a distinct zero-based `NODE_RANK` on each node. Use the same paths and `NGPU` on all nodes. Once all nodes finish, run the printed selection command once. It checks that all expected shards are complete and compatible.

To check the selection step without a model or GPU, run it on the synthetic scores in `examples/part_0.jsonl`:

```bash
python3 -m snas.select --parts examples/part_0.jsonl --budget 200000 --out-ids out/smoke/selected_ids.json
```

## Calibrated head sets

| File | Scoring model | Heads |
|---|---|---|
| [`heads/llama3.1-8b.json`](heads/llama3.1-8b.json) | Llama-3.1-8B | 30 |
| [`heads/qwen3-8b-base.json`](heads/qwen3-8b-base.json) | Qwen3-8B-Base | 26 |
| [`heads/qwen3.5-9b-base.json`](heads/qwen3.5-9b-base.json) | Qwen3.5-9B-Base (full-attention layers only) | 46 |

These are the head sets used in the paper.

## Score and select a corpus

How SNAS scores each document (Sec. 3.3 of the paper):

1. **Query rows.** Sample 2,048 evenly spaced query rows from zero-based position 4,097 to the end of the scored prefix.
2. **Distant-attention allocation `a(d)`.** LongAttn's long-range statistic (proportion and variance of attention from the last 3/4 of the sequence to the first 3/4), averaged over `H_M`. `select.py` turns it into `a(d) = minmax(a_prop) - 0.5 * minmax(a_var)`.
3. **Retrieved content `v(d)`.** For each query row, keys more than 4,096 tokens back are grouped into geometric bands (`4096, 5793, 8192, …, 65536`). The row score sums `||sum_j A(q, j) z_j||` over the bands, times `1 -` the share of this distant attention that lands on key positions 0 to 511. Per head, take the mean of the top 1% rows, then the mean over heads.
4. **Selection.** Documents are ranked by `S(d) = rank(a(d)) + rank(v(d))` and taken whole until the token budget is reached.

Notes:

- By default, SNAS scores the first 64K tokens and skips documents shorter than 8K. For the 128K scoring experiment, set `SEQLEN=131072`. The two additional distance bands end at 92,682 and 131,072 tokens. The last band is clipped to the scored length.
- A selected document counts with all of its tokens. The scoring model's tokenizer is used by default. Pass `--doc-tokens counts.json` (data_id → tokens) to `snas.select` to count with another tokenizer; in the paper budgets are counted with the Llama-3 tokenizer of the trained model.
- For Qwen3-8B-Base, YaRN is added automatically beyond its native 32K context.
- In an 80-document test with Llama-3.1-8B on two GPUs, `FUSE=1` (`snas.score --fuse`) reduced end-to-end time from 204 s to 194 s with identical scores.

## Results at a glance

Average over Common Crawl, arXiv and Books. Means over three runs. Best per column in **bold**, second best underlined.

**Llama-3.1-8B scorer**

| Method | HELMET* | LB v2 | RULER | MRCR-v2 | Ovr. |
|---|:---:|:---:|:---:|:---:|:---:|
| LongFilter | <u>64.95</u> | 26.13 | <u>74.90</u> | <u>15.83</u> | <u>45.45</u> |
| LongAttn | 58.77 | 24.80 | 74.19 | 11.92 | 42.42 |
| LADM | 63.16 | <u>26.17</u> | 74.45 | 14.91 | 44.67 |
| **SNAS** | **64.97** | **27.08** | **75.15** | **16.04** | **45.81** |

**Qwen3-8B-Base scorer**

| Method | HELMET* | LB v2 | RULER | MRCR-v2 | Ovr. |
|---|:---:|:---:|:---:|:---:|:---:|
| LongFilter | **65.01** | **27.03** | 73.79 | **14.95** | <u>45.20</u> |
| LongAttn | 62.56 | 26.33 | <u>74.86</u> | 13.21 | 44.24 |
| LADM | 61.53 | 24.40 | 74.06 | 13.19 | 43.30 |
| **SNAS** | <u>64.89</u> | <u>26.83</u> | **75.46** | <u>14.74</u> | **45.48** |

**Scoring cost on Common Crawl (Llama-3.1-8B scorer)**

| Method | Ovr. | doc/s | GPU-h |
|---|:---:|:---:|:---:|
| LongFilter | 45.45 | 0.125 | 348.10 |
| LongAttn | 42.42 | 0.484 | 90.10 |
| LADM | 44.67 | 0.064 | 678.60 |
| **SNAS** | **45.81** | 0.225 | 194.20 |

Head calibration adds 49.0 GPU-h once per model (7.4 at 32K, 17.4 at 64K, 24.2 at 128K). Scoring cost is recovered after about 50K documents, roughly 3.2B tokens.

## Calibrate heads for a new model

```bash
MODEL=/path/to/model POOLS=/path/to/pools OUT=out/calib NGPU=8 bash scripts/calibrate.sh
```

`POOLS` holds one directory per tier (`32768`, `65536`, `131072`). Each contains a `pool.jsonl` and a `split.json`, shown below in that order. The `input_ids` array is shortened here. Each real document must have exactly as many tokens as its tier specifies.

```json
{"data_id": "book_00001", "domain": "book", "input_ids": [791, 3363, 315]}
```

```json
{"cal": ["arxiv_00001", "book_00001"], "test": ["arxiv_00002"]}
```

`python3 -m snas.build_pool` builds both files from raw jsonl files with `content` fields. Defaults follow Section 4.1 of the paper, and the head set is written to `out/calib/H_M.json`. For Llama-3.1-8B, calibration takes about 49 GPU-hours on H800 GPUs.

As in the paper implementation, evidence localization compares adjacent context lengths only when both fit before the target. At the 32K tier, most targets therefore have no 16K-to-32K comparison. This restriction applies to calibration, not document scoring.

## Citation

```bibtex
@misc{feng2026calibratinglongrangeattentionsemantic,
      title={Calibrating Long-Range Attention with Semantic Needles for Long-Context Pretraining Data Selection},
      author={Junhao Feng and Pengtao Ma and Suyu Zhang and Jinlin Yu and Yakun Hu and Wanru Zhang and Runlong Li and Yi Liu and Weichong Yin and Dianhai Yu},
      year={2026},
      eprint={2612.45860},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.45860},
}
```

## License

Apache License 2.0, see [`LICENSE`](LICENSE).
