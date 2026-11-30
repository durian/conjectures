#!/usr/bin/env bash
# CPU stages: prepare, tune one configuration, or fit one selected configuration.
# Required environment variable: BERTOPIC_STAGE=prepare|tune_prepare|tune|full
# Tuning arrays pass CONFIGURATION_INDEX through Slurm's array task id.
#SBATCH --job-name=bertopic-posts
#SBATCH --partition=lu48
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-bertopic-%A_%a.out
#SBATCH --error=slurm-bertopic-%A_%a.err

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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONUNBUFFERED=1
CONFIG_ARGS=()
if [[ -n "${BERTOPIC_CONFIG_PATH:-}" ]]; then
  CONFIG_ARGS=(--configuration-path "$BERTOPIC_CONFIG_PATH")
fi

if [[ -z "${BERTOPIC_STAGE:-}" ]]; then
  echo 'Set BERTOPIC_STAGE to prepare, tune_prepare, tune, or full.' >&2
  exit 2
fi

if [[ "$BERTOPIC_STAGE" == 'tune' ]]; then
  CONFIGURATION_INDEX="${CONFIGURATION_INDEX:-${SLURM_ARRAY_TASK_ID:-}}"
  if [[ -z "$CONFIGURATION_INDEX" ]]; then
    echo 'Tuning requires CONFIGURATION_INDEX or a Slurm array task id.' >&2
    exit 2
  fi
  python "$WORKFLOW_HELPER_FOLDER/run_bertopic_cosmos.py" --stage tune --configuration-index "$CONFIGURATION_INDEX" "${CONFIG_ARGS[@]}"
elif [[ "$BERTOPIC_STAGE" == 'full' ]]; then
  if [[ -z "${CONFIGURATION_NAME:-}" ]]; then
    echo 'Full fitting requires CONFIGURATION_NAME, for example c2.' >&2
    exit 2
  fi
  python "$WORKFLOW_HELPER_FOLDER/run_bertopic_cosmos.py" --stage full --configuration-name "$CONFIGURATION_NAME" "${CONFIG_ARGS[@]}"
elif [[ "$BERTOPIC_STAGE" == 'prepare' ]]; then
  python "$WORKFLOW_HELPER_FOLDER/run_bertopic_cosmos.py" --stage prepare "${CONFIG_ARGS[@]}"
elif [[ "$BERTOPIC_STAGE" == 'tune_prepare' ]]; then
  python "$WORKFLOW_HELPER_FOLDER/run_bertopic_cosmos.py" --stage tune_prepare "${CONFIG_ARGS[@]}"
else
  echo "Unknown BERTOPIC_STAGE: $BERTOPIC_STAGE" >&2
  exit 2
fi
