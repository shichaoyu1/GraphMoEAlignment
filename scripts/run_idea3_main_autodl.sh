#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
base="$repo/output/idea3_main"
swap=${IDEA3_SWAP_SOURCE:-"$repo/output/idea3_sequence_swap/run_20261217_154041_ev07eL"}
metadata=${IDEA3_METADATA:-/root/autodl-tmp/dataset/UTSW_Glioma_Metadata-2-1.tsv}
data_root=${IDEA3_DATA_ROOT:-/root/autodl-tmp/dataset/UTSW-Glioma}
inputs=${IDEA3_SEQUENCE_INPUTS:-"$repo/output/sequence_external_v1.npz"}
python_bin=${IDEA3_PYTHON:-python}
if (( $# > 1 )) || [[ $# == 1 && $1 != --smoke ]]; then
  echo "Usage: bash $0 [--smoke]" >&2
  exit 2
fi
if [[ ! -s "$inputs" && -z "${IDEA3_SEQUENCE_INPUTS:-}" ]]; then
  inputs="$repo/output/idea3_sequence_external/sequence_external_v1.npz"
fi
mkdir -p -- "$base"
run=$(mktemp -d "$base/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
log="$run/run.log"
command -v "$python_bin" >/dev/null || { echo "Python unavailable: $python_bin" | tee "$log" >&2; exit 1; }
[[ -d "$data_root/BT0075" ]] || { echo "Check IDEA3_DATA_ROOT: missing $data_root/BT0075" | tee "$log" >&2; exit 1; }
files=("$metadata" "$inputs")
if (( $# == 0 )); then
  files+=("$swap/summary.json" "$swap"/{UTSW,WAW,TCGA}/pair_predictions.csv)
fi
for file in "${files[@]}"; do
  [[ -s "$file" ]] || { echo "Missing input: $file" | tee "$log" >&2; exit 1; }
done
nohup "$python_bin" -u "$repo/scripts/run_idea3_module.py" glioma.cli.idea3_main_train \
  --swap "$swap" --inputs "$inputs" --metadata "$metadata" --data-root "$data_root" \
  --device "${IDEA3_DEVICE:-cuda}" --batch-size "${IDEA3_BATCH_SIZE:-8}" --output "$run" \
  "$@" </dev/null >"$log" 2>&1 &
pid=$!
echo "$pid" >"$run/run.pid"
printf 'PID %s\nLog: %s\nResults: %s/summary.json\n' "$pid" "$log" "$run"
