#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
base="$repo/output/idea3_sequence_swap"
source_dir=${IDEA3_SEQUENCE_SOURCE:-"$repo/output/idea3_sequence/run_20261217_103611_7VTr7f"}
inputs=${IDEA3_SEQUENCE_INPUTS:-"$repo/output/sequence_external_v1.npz"}
reference=${IDEA3_SEQUENCE_REFERENCE:-"$repo/output/idea3_sequence_external/run_20261217_151657_vUPigy"}
metadata=${IDEA3_METADATA:-/root/autodl-tmp/dataset/UTSW_Glioma_Metadata-2-1.tsv}
data_root=${IDEA3_DATA_ROOT:-/root/autodl-tmp/dataset/UTSW-Glioma}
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
files=("$metadata" "$inputs" "$source_dir"/{summary.json,oof_predictions.csv,fold0_shared.pt})
extra=()
if (( $# == 0 )); then
  files+=("$source_dir"/fold{1..4}_shared.pt)
  if [[ -n "${IDEA3_SEQUENCE_REFERENCE:-}" || ( -s "$reference/summary.json" && -s "$reference/WAW/pair_predictions.csv" && -s "$reference/TCGA/pair_predictions.csv" ) ]]; then
    extra+=(--reference "$reference")
    files+=("$reference/summary.json" "$reference"/{WAW,TCGA}/pair_predictions.csv)
  else
    echo "Previous external pair files unavailable. Only UTSW replay will be checked." | tee "$log"
  fi
fi
for file in "${files[@]}"; do
  [[ -s "$file" ]] || { echo "Missing input: $file" | tee -a "$log" >&2; exit 1; }
done
nohup "$python_bin" -u "$repo/scripts/run_idea3_module.py" glioma.cli.idea3_sequence_swap \
  --source "$source_dir" --inputs "$inputs" --metadata "$metadata" --data-root "$data_root" \
  --device "${IDEA3_DEVICE:-cuda}" --batch-size "${IDEA3_BATCH_SIZE:-8}" --output "$run" \
  "${extra[@]}" "$@" </dev/null >>"$log" 2>&1 &
pid=$!
echo "$pid" >"$run/run.pid"
printf 'PID %s\nLog: %s\nResults: %s/summary.json\n' "$pid" "$log" "$run"
