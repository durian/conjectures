# Full-post multilingual topic modelling

This folder contains a notebook, COSMOS Slurm scripts, a Python runner and requirements. Input data, model outputs, the project account and personal paths are not included. The notebook expects its input at `input/antigender_multiplatform_preprocessed_v1.parquet` inside this folder; it writes results under `outputs/` and the model cache under `models/`.

Before opening Jupyter, choose your own paths and COSMOS allocation in a terminal. Replace the example paths and account with your own:

```bash
export CODE_ROOT="/path/to/Topic_modeling"
export SLURM_ACCOUNT="your-compute-project"
cd "$CODE_ROOT"
mkdir -p input
# Copy your own input Parquet to input/antigender_multiplatform_preprocessed_v1.parquet
module load GCCcore/13.2.0
module load Python/3.11.5
python -m venv .venv-bertopic
source .venv-bertopic/bin/activate
python -m pip install -r requirements-cosmos-bertopic.txt
python install_cosmos_bertopic_kernel.py
jupyter lab
```

Select the named kernel and follow the notebook. Its Markdown checkpoints contain the commands for submitting the preparation, GPU embedding and CPU grid jobs from a COSMOS terminal. Its defaults produce 54 full-corpus fits, with at most two array jobs running at once; adjust the grid before submitting if needed. The input is not supplied here. When launching Jupyter from a desktop application, provide `SLURM_ACCOUNT` through its environment or the ignored `cosmos_private.json` file in this folder.

The Slurm scripts contain example COSMOS partitions and resource requests. Check project access, modules, partition limits, model download/cache availability and resource needs before submitting. The notebook has been exercised on a small local pilot; the 512-token GPU workload and 54 full-corpus fits have not been tested end-to-end on COSMOS. Set `MAX_GRID_CONFIGURATIONS = 1` for the first full-corpus COSMOS pilot; the notebook explains how to submit the full grid afterward.
