#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./run_pipeline_seeds.sh N [BASE_SEED]
# Examples:
#   ./run_pipeline_seeds.sh 3          # seeds: 1337, 1338, 1339
#   ./run_pipeline_seeds.sh 5 5000     # seeds: 5000..5004

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 N [BASE_SEED]" >&2
  exit 1
fi

N="${1}"
BASE_SEED="${2:-1337}"

# Paths to your scripts (adjust if needed)
GEN_DATA=generate_dataset.py          # provides save_dataset(...)
GEN_ACTS=generate_activations.py      # CLI
TRAIN=train_probes.py                 # CLI
BIND=binding_score.py                 # CLI

# Ensure scripts exist
for f in "$GEN_DATA" "$GEN_ACTS" "$TRAIN" "$BIND"; do
  [[ -f "$f" ]] || { echo "Missing: $f" >&2; exit 1; }
done

mkdir -p dataset activations probes plots

for i in $(seq 0 $((N-1))); do
  SEED=$((BASE_SEED + i))

  DATA_DIR="dataset/seed_${SEED}"
  ACTS_DIR="activations/seed_${SEED}"
  PROBES_DIR="probes/seed_${SEED}"
  PLOTS_DIR="plots/seed_${SEED}"

  echo "=============================="
  echo "Run $((i+1)) / $N  (seed=${SEED})"
  echo "=============================="

  # 1) Generate dataset (keep all non-seed params at their defaults)
  #    We import and call save_dataset() directly so we can pass the seed and output dir.
  echo "[1/4] Generating dataset -> ${DATA_DIR}"
  python - <<PY
from pathlib import Path
from generate_dataset import save_dataset  # uses your implementation
# Keep defaults; just override out_dir and seed. Adjust num_images/min/max if your defaults differ.
save_dataset(
    out_dir="${DATA_DIR}",
    num_images=1000,     # matches the example default in your file
    seed=${SEED},
    random_mode=True,
    min_objects=5,
    max_objects=5,
)
print("Dataset saved to: ${DATA_DIR}")
PY

  # 2) Generate activations (CLI; keep defaults except I/O paths)
  echo "[2/4] Extracting activations -> ${ACTS_DIR}"
  python "$GEN_ACTS" \
    --data_root "${DATA_DIR}" \
    --out_dir "${ACTS_DIR}"

  # 3) Train probes (CLI; keep defaults except I/O paths & seed)
  echo "[3/4] Training probes -> ${PROBES_DIR}"
  python "$TRAIN" \
    --acts_dir "${ACTS_DIR}" \
    --out_dir "${PROBES_DIR}" \
    --seed "${SEED}"

  # 4) Binding score & plots (CLI; keep defaults except I/O paths)
  echo "[4/4] Computing binding scores -> ${PLOTS_DIR}"
  python "$BIND" \
    --probes_dir "${PROBES_DIR}" \
    --out_dir "${PLOTS_DIR}" \
    --title "Binding Score per Layer (seed=${SEED})"

  echo "Done (seed=${SEED})."
done

echo "All ${N} run(s) completed."

echo "Aggregating binding scores across all runs..."
python multiple_runs/aggregate_binding_scores.py \
  --plots_root plots \
  --probes_root probes \
  --seed_glob "seed_*" \
  --out_dir plots/aggregate \
  --title_binding "Probe3 Binding Score (mean ± std across ${N} runs)" \
  --title_loss    "CE Loss Diff (P4 - P3) (mean ± std across ${N} runs)"