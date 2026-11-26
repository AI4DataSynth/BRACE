#!/usr/bin/env bash
set -euo pipefail

work=~/followup_20260929/tabpfn_series
e6=~/followup_20260928/new_tfm
base=~/financial_graph_prevalidation_20260919
claims=~/.gpu_claims
python="$base/.venv/bin/python"
data="$base/upstream/interbank/datasets"
cpu="$base/runs/brace_dev_20260925_170858/out"
reference="$e6/output/new_tfm_tabpfn25_2019"
lock=""

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export TABPFN_DISABLE_TELEMETRY=1
export PYTHONPATH="$e6/site"

release() {
  if [[ -n "$lock" ]]; then
    rmdir "$lock"
    lock=""
  fi
}

finish() {
  local status=$?
  release
  if ((status != 0)); then
    printf 'exit_status=%s\n' "$status" > "$work/failed.txt"
  fi
}
trap finish EXIT

gpu_is_free() {
  local bus apps
  bus="$(nvidia-smi -i "$1" --query-gpu=pci.bus_id --format=csv,noheader | tr -d '[:space:]')" || return 1
  [[ -n "$bus" ]] || return 1
  apps="$(nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader)" || return 1
  ! printf '%s\n' "$apps" |
    awk -F, -v bus="$bus" '{gsub(/[[:space:]]/, "", $1); if ($1 == bus && $2 ~ /[0-9]/) found=1}
      END {exit(found ? 0 : 1)}'
}

claim_free_gpu() {
  local gpu path
  while true; do
    for gpu in 0 1 2 3; do
      path="$claims/gpu$gpu"
      if ! mkdir "$path" 2>/dev/null; then
        continue
      fi
      if gpu_is_free "$gpu"; then
        lock="$path"
        export CUDA_VISIBLE_DEVICES="$gpu"
        printf 'claimed_gpu=%s time=%s\n' "$gpu" "$(date -u +%FT%TZ)"
        return
      fi
      rmdir "$path"
    done
    printf 'waiting_for_free_gpu=%s\n' "$(date -u +%FT%TZ)"
    sleep 60
  done
}

weight_path() {
  case "$1" in
    C1) printf '%s\n' "$e6/weights/tabpfn_2_5/tabpfn-v2.5-classifier-v2.5_default.ckpt" ;;
    C2) printf '%s\n' "$work/weights/C2/tabpfn-v2.5-classifier-v2.5_default-2.ckpt" ;;
    C3) printf '%s\n' "$work/weights/C3/tabpfn-v2.6-classifier-v2.6_default.ckpt" ;;
    C4) printf '%s\n' "$work/weights/C4/tabpfn-v3-classifier-v3_default.ckpt" ;;
    C5) printf '%s\n' "$work/weights/C5/tabpfn-v3.5-20260909.safetensors" ;;
    *) return 2 ;;
  esac
}

run_one() {
  local mode="$1" candidate="$2" year="$3" label="$4"
  local weight
  weight="$(weight_path "$candidate")"
  while [[ ! -s "$weight" ]]; do
    printf 'waiting_for_weight=%s time=%s\n' "$candidate" "$(date -u +%FT%TZ)"
    sleep 60
  done
  claim_free_gpu
  if ! gpu_is_free "$CUDA_VISIBLE_DEVICES"; then
    printf 'gpu_became_busy=%s\n' "$CUDA_VISIBLE_DEVICES"
    release
    return 75
  fi
  printf 'starting=%s gpu=%s time=%s\n' "$label" "$CUDA_VISIBLE_DEVICES" "$(date -u +%FT%TZ)"
  nice -n 10 "$python" -u "$work/series.py" "$mode" \
    --candidate "$candidate" --year "$year" --data-dir "$data" --cpu-dir "$cpu" \
    --e6-code-dir "$e6/code" --weights "$weight" --manifest "$work/weights_manifest.json" \
    --reference "$reference" --output-dir "$work/results" \
    > "$work/logs/$label.log" 2>&1
  printf 'finished=%s time=%s\n' "$label" "$(date -u +%FT%TZ)"
  release
}

test ! -e "$work/complete.txt"
test ! -e "$work/failed.txt"
mkdir -p "$work/results" "$work/logs"
for candidate in C1 C5 C4 C3 C2; do
  label="selfcheck_$candidate"
  test ! -e "$work/results/${label}_2019Q1.json"
  run_one selfcheck "$candidate" 2019 "$label"
  test -s "$work/results/${label}_2019Q1.json"
done
printf 'passed_utc=%s\n' "$(date -u +%FT%TZ)" > "$work/selfcheck_passed.txt"

for candidate in C5 C4 C3 C2; do
  for year in 2019 2020 2021 2022; do
    label="series_${candidate}_${year}"
    test ! -e "$work/results/$label.json"
    test ! -e "$work/results/${label}_arrays.npz"
    run_one run "$candidate" "$year" "$label"
    test -s "$work/results/$label.json"
    test -s "$work/results/${label}_arrays.npz"
    printf 'completed_utc=%s\n' "$(date -u +%FT%TZ)" > "$work/results/$label.done"
  done
done
printf 'completed_utc=%s\n' "$(date -u +%FT%TZ)" > "$work/complete.txt"
