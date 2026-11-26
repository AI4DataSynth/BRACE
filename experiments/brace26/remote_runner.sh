#!/usr/bin/env bash
set -euo pipefail

work=~/followup_20260929/brace26
base=~/financial_graph_prevalidation_20260919
series=~/followup_20260929/tabpfn_series
e6=~/followup_20260928/new_tfm
claims=~/.gpu_claims
python="$base/.venv/bin/python"
data="$base/upstream/interbank/datasets"
weight="$series/weights/C3/tabpfn-v2.6-classifier-v2.6_default.ckpt"
reference="$series/results"
mode="${1:?expected selfcheck or run}"
lock=''

export CUDA_DEVICE_ORDER=PCI_BUS_ID TABPFN_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$e6/site"

release() {
  if [[ -n "$lock" ]]; then rmdir "$lock"; lock=''; fi
}
finish() {
  local status=$?
  release
  if ((status != 0)); then printf 'exit_status=%s\n' "$status" > "$work/failed.txt"; fi
}
trap finish EXIT

busy() {
  local uuid="$1" used="$2" apps
  apps="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)" || return 0
  (( used > 1024 )) || grep -Fq "$uuid," <<< "$apps"
}
claim_free_gpu() {
  local index uuid used path
  while true; do
    while IFS=, read -r index uuid used; do
      index="${index//[[:space:]]/}"
      uuid="${uuid//[[:space:]]/}"
      used="${used//[[:space:]]/}"
      busy "$uuid" "$used" && continue
      path="$claims/gpu$index"
      if mkdir "$path" 2>/dev/null; then
        used="$(nvidia-smi --id="$index" --query-gpu=memory.used --format=csv,noheader,nounits)"
        if busy "$uuid" "${used//[[:space:]]/}"; then rmdir "$path"; continue; fi
        lock="$path"
        export CUDA_VISIBLE_DEVICES="$index"
        printf 'claimed_gpu=%s time=%s\n' "$index" "$(date -u +%FT%TZ)"
        return
      fi
    done < <(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits)
    printf 'waiting_for_free_gpu=%s\n' "$(date -u +%FT%TZ)"
    sleep 60
  done
}

cd "$work"
test ! -e failed.txt
mkdir -p logs output_final results
test -s "$weight"
if [[ "$mode" == selfcheck ]]; then
  test ! -e results/selfcheck.done
  claim_free_gpu
  nice -n 10 "$python" -u selfcheck_gpu.py \
    --data-dir "$data" --cpu-dir output_final --reference "$reference/series_C3_2019" \
    --ckpt "$weight" --output results/selfcheck_gpu.json > logs/selfcheck_gpu.log 2>&1
  "$python" -c 'import json; r=json.load(open("results/selfcheck_gpu.json")); assert r["status"] == "passed" and r["cells"] == 27'
  touch results/selfcheck.done
  printf 'selfcheck_passed=%s\n' "$(date -u +%FT%TZ)"
elif [[ "$mode" == run ]]; then
  test -f results/selfcheck.done
  test ! -e results/all.done
  for year in 2019 2020 2021 2022; do
    claim_free_gpu
    printf 'starting=tabpfn_%s gpu=%s time=%s\n' "$year" "$CUDA_VISIBLE_DEVICES" "$(date -u +%FT%TZ)"
    nice -n 10 "$python" -u package/run_brace.py tabpfn \
      --data-dir "$data" --year "$year" --output-dir output_final --ckpt "$weight" \
      > "logs/tabpfn_${year}.log" 2>&1
    test -s "output_final/tabpfn_${year}.json"
    test -s "output_final/tabpfn_${year}_arrays.npz"
    touch "results/tabpfn_${year}.done"
    release
    printf 'finished=tabpfn_%s time=%s\n' "$year" "$(date -u +%FT%TZ)"
  done
  nice -n 10 "$python" -u compare_series.py \
    --output-dir output_final --reference-dir "$reference" \
    --selfcheck results/selfcheck_gpu.json --output results/series_full_comparison.json \
    > logs/compare_series.log 2>&1
  nice -n 10 "$python" -u package/run_brace.py stack \
    --output-dir output_final --mode frozen > logs/stack.log 2>&1
  test -s output_final/brace_frozen.json
  test -s output_final/brace_frozen_arrays.npz
  touch results/all.done
  printf 'all_done=%s\n' "$(date -u +%FT%TZ)"
else
  printf 'expected selfcheck or run\n' >&2
  exit 2
fi
