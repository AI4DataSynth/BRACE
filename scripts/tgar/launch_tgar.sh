#!/usr/bin/env bash
# Run a queue of TGAR jobs on one GPU, in the foreground of a detached caller:
#   setsid nohup bash scripts/tgar/launch_tgar.sh <gpu> <out dir> <job>... > /dev/null 2>&1 < /dev/null &
# (from the repository root). A job is native:<run>:<epochs>[:<net>] (upstream train.py, unchanged, through
# run_native_tgar.py) or protocol:<target>:<seed>[:<net>] (train_tgar.py); <net> is TGAR (the default), GCN
# or GAT. Before every job the card must be free twice, 10 s apart: no compute process, < 512 MiB used,
# <= 5 % utilisation. A busy card stops the queue, never shares it.
# Writes <out>/queue_gpu<gpu>.log; on every exit also queue_gpu<gpu>.log.done with the exit
# status: 0 = every job finished; 1 = not run from the repository root; 2 = a malformed job; 3 = the card
# was busy; 4 = at least one job failed. The data root is DATA_DIR (default upstream/interbank/datasets), e.g.
#   DATA_DIR=<root> setsid nohup bash scripts/tgar/launch_tgar.sh ...  (native jobs run on AI4Risk only)
set -uo pipefail
gpu="${1:?gpu index}"; out="${2:?output dir}"; shift 2
data="${DATA_DIR:-upstream/interbank/datasets}"
mkdir -p "$out"
log="$out/queue_gpu$gpu.log"
rm -f "$log.done"
trap 'echo $? > "$log.done"' EXIT
[ -f scripts/tgar/train_tgar.py ] || { echo "run from the repository root" > "$log"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID

card_free() {
  local apps mem util
  apps=$(nvidia-smi --id="$gpu" --query-compute-apps=pid --format=csv,noheader | grep -c .)
  read -r mem util < <(nvidia-smi --id="$gpu" --query-gpu=memory.used,utilization.gpu \
                         --format=csv,noheader,nounits | tr -d ',')
  [ "$apps" -eq 0 ] && [ "$mem" -lt 512 ] && [ "$util" -le 5 ]
}

wait_free() {
  # free twice, 10 s apart. A busy card gets three more looks, 30 s apart: right after one of our own
  # jobs exits, the utilisation sample can still show it.
  local look
  for look in 1 2 3 4; do
    if card_free; then
      sleep 10
      card_free && return 0
    fi
    sleep 30
  done
  return 1
}

run_queue() {
  local job kind a b failed=0
  for job in "$@"; do
    IFS=: read -r kind a b net <<< "$job"
    net="${net:-TGAR}"
    if ! wait_free; then echo "GPU $gpu busy before $job: queue stopped"; return 3; fi
    echo "$(date -u +%H:%M:%SZ) start $job on GPU $gpu"
    case "$kind" in
      native)
        CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 \
          .venv/bin/python scripts/tgar/run_native_tgar.py --data-dir "$data" \
            --runs "$a" --epochs "$b" --net "$net" --output-dir "$out" || { echo "FAILED $job"; failed=1; } ;;
      protocol)
        CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 \
          .venv/bin/python scripts/tgar/train_tgar.py --data-dir "$data" \
            --mode protocol --target "$a" --seed "$b" --net "$net" --output-dir "$out" \
            || { echo "FAILED $job"; failed=1; } ;;
      *) echo "malformed job $job"; return 2 ;;
    esac
  done
  echo "$(date -u +%H:%M:%SZ) queue finished (failed=$failed)"
  [ "$failed" -eq 0 ] || return 4
}

run_queue "$@" > "$log" 2>&1
