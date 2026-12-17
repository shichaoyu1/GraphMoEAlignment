#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
base="$repo/output/idea3_sequence"
data_root=${IDEA3_DATA_ROOT:-/root/autodl-tmp/dataset/UTSW-Glioma}
metadata=${IDEA3_METADATA:-/root/autodl-tmp/dataset/UTSW_Glioma_Metadata-2-1.tsv}
python_bin=${IDEA3_PYTHON:-python}
if (( $# > 1 )) || [[ $# == 1 && $1 != --smoke ]]; then
  echo "Usage: bash $0 [--smoke]" >&2
  exit 2
fi
mkdir -p -- "$base"
run=$(mktemp -d "$base/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
log="$run/run.log"
command -v "$python_bin" >/dev/null || { echo "Python unavailable: $python_bin" | tee "$log" >&2; exit 1; }
[[ -d "$data_root/BT0075" ]] || { echo "Check IDEA3_DATA_ROOT: missing $data_root/BT0075" | tee "$log" >&2; exit 1; }
[[ -s "$metadata" ]] || { echo "Check IDEA3_METADATA: missing $metadata" | tee "$log" >&2; exit 1; }
nohup "$python_bin" -u "$repo/scripts/run_idea3_module.py" glioma.cli.idea3_sequence \
  --data-root "$data_root" --metadata "$metadata" --output "$run" \
  --device "${IDEA3_DEVICE:-cuda}" --batch-size "${IDEA3_BATCH_SIZE:-8}" "$@" \
  </dev/null >"$log" 2>&1 &
pid=$!
echo "$pid" >"$run/run.pid"
printf 'PID %s\nLog: %s\nResults: %s/summary.json\n' "$pid" "$log" "$run"
