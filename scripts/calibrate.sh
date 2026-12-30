#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
MODEL=${MODEL:?set MODEL (path of the scoring model)}
POOLS=${POOLS:?set POOLS (directory with one pool per tier)}
OUT=${OUT:?set OUT (output directory)}
NGPU=${NGPU:-8}
SPLIT=${SPLIT:-cal}
KAPPA=${KAPPA:-50}
DEVICE=${DEVICE:-cuda:0}

declare -A LEVELS=([32768]=4096,8192,16384,32768 [65536]=4096,8192,16384,32768
                   [131072]=4096,8192,16384,32768,65536)
declare -A PMIN=([32768]=16384 [65536]=32768 [131072]=65536)
declare -A EDGES=([32768]=4096,8192,16384,32768 [65536]=4096,8192,16384,32768,65536
                  [131072]=4096,8192,16384,32768,65536,131072)

mkdir -p "$OUT/logs"
wait_all() {
  for p in "$@"; do wait "$p" || { echo "a shard failed, see $OUT/logs" >&2; exit 1; }; done
}

for T in 32768 65536 131072; do
  echo "== tier $T: semantic needles"
  pids=()
  for g in $(seq 0 $((NGPU - 1))); do
    CUDA_VISIBLE_DEVICES=$g python3 -m snas.find_needles --model "$MODEL" --pool "$POOLS/$T" \
      --total-len "$T" --split "$SPLIT" --levels "${LEVELS[$T]}" --p-min "${PMIN[$T]}" \
      --shard "$g" --num-shards "$NGPU" --device "$DEVICE" --out-dir "$OUT/needles/$T" \
      > "$OUT/logs/needles_${T}_$g.log" 2>&1 &
    pids+=($!)
  done
  wait_all "${pids[@]}"
  python3 -m snas.find_needles --merge --split "$SPLIT" --levels "${LEVELS[$T]}" --out-dir "$OUT/needles/$T"

  echo "== tier $T: head enrichment"
  pids=()
  for g in $(seq 0 $((NGPU - 1))); do
    CUDA_VISIBLE_DEVICES=$g python3 -m snas.head_enrichment --model "$MODEL" --pool "$POOLS/$T" \
      --total-len "$T" --split "$SPLIT" --needles-dir "$OUT/needles/$T" --p-min "${PMIN[$T]}" \
      --edges "${EDGES[$T]}" --shard "$g" --num-shards "$NGPU" --device "$DEVICE" \
      --out-dir "$OUT/enrich/$T" \
      > "$OUT/logs/enrich_${T}_$g.log" 2>&1 &
    pids+=($!)
  done
  wait_all "${pids[@]}"
  python3 -m snas.head_enrichment --merge --split "$SPLIT" --out-dir "$OUT/enrich/$T"
done

python3 -m snas.build_head_set --enrich-root "$OUT/enrich" --split "$SPLIT" --kappa "$KAPPA" \
  --tiers 32768,65536,131072 --model-name "$(basename "$MODEL")" --out "$OUT/H_M.json"
