#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
MODEL=${MODEL:?set MODEL (path of the scoring model)}
HEADS=${HEADS:?set HEADS (head-set json)}
POOL=${POOL:?set POOL (directory of candidate *.jsonl)}
OUT=${OUT:?set OUT (output directory)}
BUDGET=${BUDGET:-1.6e9}
SEQLEN=${SEQLEN:-65536}
NGPU=${NGPU:-8}
NODE_RANK=${NODE_RANK:-0}
NNODES=${NNODES:-1}
DEVICE=${DEVICE:-cuda:0}
FUSE=${FUSE:-}
RESUME=${RESUME:-0}

FUSE_ARG=()
[ -z "$FUSE" ] || FUSE_ARG+=(--fuse)
RESUME_ARG=()
case "$RESUME" in
  0) ;;
  1) RESUME_ARG+=(--resume) ;;
  *) echo "RESUME must be 0 or 1" >&2; exit 1 ;;
esac
if ! [[ $NGPU =~ ^[1-9][0-9]*$ && $NNODES =~ ^[1-9][0-9]*$ &&
        $NODE_RANK =~ ^(0|[1-9][0-9]*)$ && $NODE_RANK -lt $NNODES ]]; then
  echo "Expected NGPU, NNODES > 0 and 0 <= NODE_RANK < NNODES" >&2
  exit 1
fi

NSHARD=$((NNODES * NGPU))
SCORE=(python3 -m snas.score --model "$MODEL" --heads "$HEADS" --pool "$POOL"
       --seq-len "$SEQLEN" --nshard "$NSHARD" --device "$DEVICE" "${FUSE_ARG[@]}")
if [ "$RESUME" = 1 ]; then
  "${SCORE[@]}" --check-resume --out "$OUT"
else
  for ((g = 0; g < NGPU; ++g)); do
    part="$OUT/part_$((NODE_RANK * NGPU + g)).jsonl"
    if [[ -e $part || -e $part.meta.json || -e $OUT/scores.jsonl || -e $OUT/selected_ids.json ]]; then
      echo "Existing results in $OUT; choose a new OUT or set RESUME=1 for the same run" >&2
      exit 1
    fi
  done
fi
mkdir -p "$OUT/logs"
wait_all() {
  local failed=0
  for p in "$@"; do wait "$p" || failed=1; done
  if [ "$failed" = 1 ]; then echo "a shard failed, see $OUT/logs" >&2; exit 1; fi
}

pids=()
for ((g = 0; g < NGPU; ++g)); do
  SH=$((NODE_RANK * NGPU + g))
  CUDA_VISIBLE_DEVICES=$g "${SCORE[@]}" --shard "$SH" "${RESUME_ARG[@]}" \
    --out "$OUT/part_$SH.jsonl" >> "$OUT/logs/score_$SH.log" 2>&1 &
  pids+=($!)
done
wait_all "${pids[@]}"

SELECT=(python3 -m snas.select --parts "$OUT" --nshard "$NSHARD" --budget "$BUDGET"
        --out-ids "$OUT/selected_ids.json" --out-scores "$OUT/scores.jsonl")
if [ "$NNODES" -eq 1 ]; then
  "${SELECT[@]}"
else
  printf 'after all %s nodes finish:\n' "$NNODES"
  printf '%q ' "${SELECT[@]}"
  printf '\n'
fi
