#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
base="$repo/output/idea3_sequence_external"
source_dir=${IDEA3_SEQUENCE_SOURCE:-"$repo/output/idea3_sequence/run_20261217_103611_7VTr7f"}
inputs=${IDEA3_SEQUENCE_INPUTS:-"$repo/output/sequence_external_v1.npz"}
python_bin=${IDEA3_PYTHON:-python}
if (( $# > 1 )) || [[ $# == 1 && $1 != --smoke ]]; then
  echo "Usage: bash $0 [--smoke]" >&2
  exit 2
fi
if [[ ! -s "$inputs" && -z "${IDEA3_SEQUENCE_INPUTS:-}" && -s "$base/sequence_external_v1.npz" ]]; then
  inputs="$base/sequence_external_v1.npz"
fi
mkdir -p -- "$base"
run=$(mktemp -d "$base/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
log="$run/run.log"
command -v "$python_bin" >/dev/null || { echo "Python unavailable: $python_bin" | tee "$log" >&2; exit 1; }
files=("$inputs" "$source_dir"/{summary.json,oof_predictions.csv,fold0_shared.pt})
if (( $# == 0 )); then
  files+=("$source_dir"/fold{1..4}_shared.pt)
fi
for file in "${files[@]}"; do
  [[ -s "$file" ]] || { echo "Missing input: $file. Check IDEA3_SEQUENCE_SOURCE and IDEA3_SEQUENCE_INPUTS." | tee "$log" >&2; exit 1; }
done
nohup "$python_bin" -u "$repo/scripts/run_idea3_module.py" glioma.cli.idea3_sequence_external \
  --source "$source_dir" --inputs "$inputs" --output "$run" \
  --device "${IDEA3_DEVICE:-cuda}" --batch-size "${IDEA3_BATCH_SIZE:-8}" "$@" \
  </dev/null >"$log" 2>&1 &
pid=$!
echo "$pid" >"$run/run.pid"
printf 'PID %s\nLog: %s\nResults: %s/summary.json\n' "$pid" "$log" "$run"
