#!/usr/bin/env bash
# GPU-only stage: create full-post LaBSE embeddings exactly once.
# Submit after the notebook has written 00_bertopic_configurations.json.
#SBATCH --job-name=bertopic-labse-posts
#SBATCH --partition=gpua100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-bertopic-embed-%j.out
#SBATCH --error=slurm-bertopic-embed-%j.err

set -euo pipefail

module purge
module load GCCcore/13.2.0
module load Python/3.11.5

: "${CODE_ROOT:?Set CODE_ROOT to the Topic_modeling folder}"
: "${BERTOPIC_RUN_ROOT:?Set BERTOPIC_RUN_ROOT to the desired results folder}"
source "$CODE_ROOT/.venv-bertopic/bin/activate"

export BERTOPIC_RUN_ROOT
WORKFLOW_HELPER_FOLDER="${WORKFLOW_HELPER_FOLDER:-$BERTOPIC_RUN_ROOT/workflow_helpers}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

CONFIG_ARGS=()
if [[ -n "${BERTOPIC_CONFIG_PATH:-}" ]]; then
  CONFIG_ARGS=(--configuration-path "$BERTOPIC_CONFIG_PATH")
fi
python "$WORKFLOW_HELPER_FOLDER/run_bertopic_cosmos.py" --stage embed "${CONFIG_ARGS[@]}"
