#!/usr/bin/env bash
# From the repository root, detached:
#   setsid nohup bash scripts/tgar/chain_after_hft.sh <hft run dir> <tgar out dir> > /dev/null 2>&1 < /dev/null &
# Waits for both HFTCRNet queues of <hft run dir> to drop their sentinels, starts the HFTCRNet 2019/2020
# evaluation on the CPU (its own sentinel eval_1920.log.done), and runs the TGAR queues on both cards
# (launch_tgar.sh checks the card is free before every job). Writes <tgar out dir>/chain.log(.done).
set -uo pipefail
hft="${1:?hft run dir}"; out="${2:?tgar out dir}"
mkdir -p "$out"
log="$out/chain.log"
rm -f "$log.done"
trap 'echo $? > "$log.done"' EXIT
[ -f scripts/tgar/launch_tgar.sh ] || { echo "run from the repository root" > "$log"; exit 1; }

native0=""; native1=""; proto0=""; proto1=""
for y in 2021 2022; do for q in 1 2 3 4; do
  native0="$native0 native:${y}Q$q:2000"; native1="$native1 native:${y}Q$q:1000"
done; done
for q in 1 2 3 4; do for s in 1234 1235 1236; do
  proto0="$proto0 protocol:2019Q$q:$s protocol:2020Q$q:$s"
  proto1="$proto1 protocol:2021Q$q:$s protocol:2022Q$q:$s"
done; done

chain() {
  until [ -f "$hft/queue_gpu0.log.done" ] && [ -f "$hft/queue_gpu1.log.done" ]; do sleep 30; done
  echo "$(date -u +%H:%M:%SZ) HFTCRNet queues done: gpu0=$(cat "$hft/queue_gpu0.log.done") gpu1=$(cat "$hft/queue_gpu1.log.done")"
  ( CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 \
      .venv/bin/python scripts/hftcrnet/eval_hft.py upstream/interbank/datasets "$hft" "$hft/eval_1920.json" 2019,2020 \
      > "$hft/eval_1920.log" 2>&1; echo $? > "$hft/eval_1920.log.done" ) &
  # shellcheck disable=SC2086
  bash scripts/tgar/launch_tgar.sh 0 "$out" $native0 $proto0 &
  # shellcheck disable=SC2086
  bash scripts/tgar/launch_tgar.sh 1 "$out" $native1 $proto1 &
  wait
  echo "$(date -u +%H:%M:%SZ) chain finished: tgar gpu0=$(cat "$out/queue_gpu0.log.done") gpu1=$(cat "$out/queue_gpu1.log.done") hft_eval=$(cat "$hft/eval_1920.log.done")"
}

chain > "$log" 2>&1
