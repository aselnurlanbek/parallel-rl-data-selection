#!/usr/bin/env bash
# End-to-end demo from a fresh checkout: splits -> embeddings/clusters -> RL and random search
# -> 1-vs-2 worker Ray replay -> final test retraining -> report. CPU is enough.
# Usage: conda activate parallel-rl-ds && bash scripts/demo.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=configs/demo.yaml
M=parallel_rl_data_selection

# Use the bundled sample splits (sample_data/) so the demo does not download AG News.
if [ ! -f data/demo/splits/manifest.json ]; then
  mkdir -p data/demo/splits
  cp sample_data/*.parquet sample_data/manifest.json data/demo/splits/
fi

python -m $M.data --config $CFG
python -m $M.cluster --config $CFG
python -m $M.search --config $CFG --method rl --force
python -m $M.search --config $CFG --method random --force
python -m $M.replay --config $CFG --force
rm -f results/demo/final/records.jsonl
python -m $M.final --config $CFG
python -m $M.report --config $CFG --out results/demo/report
echo "Demo report: results/demo/report/results.md"
