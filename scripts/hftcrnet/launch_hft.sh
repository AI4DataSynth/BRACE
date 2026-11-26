#!/usr/bin/env bash
# Run a queue of HFTCRNet trainings on one GPU, in the foreground of a detached caller:
#   setsid nohup bash scripts/hftcrnet/launch_hft.sh <gpu> <out dir> <mode:target:seed>... \
#       > /dev/null 2>&1 < /dev/null &
# (from the repository root). Before every run the card must be free twice, 10 s apart: no compute
# process, < 512 MiB used, <= 5 % utilisation. A busy card stops the queue, never shares it.
# Writes <out>/queue_gpu<gpu>.log. On every exit, it also writes queue_gpu<gpu>.log.done with the
# exit status: 0 = every job finished; 1 = not run from the repository root; 3 = the card was busy;
# 4 = at least one job failed. The data root is DATA_DIR (default upstream/interbank/datasets), e.g.
#   DATA_DIR=<root> setsid nohup bash scripts/hftcrnet/launch_hft.sh ...
set -uo pipefail
gpu="${1:?gpu index}"; out="${2:?output dir}"; shift 2
data="${DATA_DIR:-upstream/interbank/datasets}"
mkdir -p "$out"
log="$out/queue_gpu$gpu.log"
rm -f "$log.done"
trap 'echo $? > "$log.done"' EXIT
[ -f scripts/hftcrnet/train_hft.py ] || { echo "run from the repository root" > "$log"; exit 1; }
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
  # runs exits, the utilisation sample can still show it.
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
  local job mode target seed failed=0
  for job in "$@"; do
    IFS=: read -r mode target seed <<< "$job"
    if ! wait_free; then echo "GPU $gpu busy before $job: queue stopped"; return 3; fi
    echo "$(date -u +%H:%M:%SZ) start $job on GPU $gpu"
    CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 10 \
      .venv/bin/python scripts/hftcrnet/train_hft.py --data-dir "$data" \
        --mode "$mode" --target "$target" --seed "$seed" --output-dir "$out" \
      || { echo "FAILED $job"; failed=1; }
  done
  echo "$(date -u +%H:%M:%SZ) queue finished (failed=$failed)"
  [ "$failed" -eq 0 ] || return 4
}

run_queue "$@" > "$log" 2>&1
