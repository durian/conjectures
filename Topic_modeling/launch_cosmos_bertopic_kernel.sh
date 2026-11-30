#!/bin/bash
# Recreate the COSMOS Python module environment for a Desktop Jupyter kernel.
set -euo pipefail

if ! type module >/dev/null 2>&1 && [[ -f /etc/profile.d/modules.sh ]]; then
  source /etc/profile.d/modules.sh
fi

type module >/dev/null 2>&1 || {
  echo 'COSMOS module command is unavailable; cannot start the BERTopic kernel.' >&2
  exit 1
}

module purge
module load GCCcore/13.2.0
module load Python/3.11.5

CODE_FOLDER="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec "$CODE_FOLDER/.venv-bertopic/bin/python" -m ipykernel_launcher "$@"
