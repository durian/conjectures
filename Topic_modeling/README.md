# Full-post multilingual topic modelling

This folder contains a notebook, its COSMOS Slurm scripts, the Python runner, and Python requirements. The input data, model outputs, project account, and personal paths are not included.

Before opening Jupyter, choose your own paths and COSMOS allocation in a terminal. Replace the example paths and account with your own:

```bash
export CODE_ROOT="/path/to/conjectures/Topic_modeling"
export PREPROCESSED_INPUT="/path/to/input.parquet"
export BERTOPIC_RUN_ROOT="/path/to/results"
export SLURM_ACCOUNT="your-compute-project"
cd "$CODE_ROOT"
module load GCCcore/13.2.0
module load Python/3.11.5
python -m venv .venv-bertopic
source .venv-bertopic/bin/activate
python -m pip install -r requirements-cosmos-bertopic.txt
python -m ipykernel install --user --name full-post-bertopic --display-name "Python 3.11 (full-post BERTopic)"
jupyter lab
```

Select the named kernel and follow the notebook. The notebook prints the commands for submitting each stage. The required input is a Parquet file with the column schema described in the notebook and runner; it is not supplied here. When launching Jupyter from a desktop application, make sure these environment variables are available to the Jupyter server and kernel.

The Slurm scripts contain example COSMOS partitions and resource requests. Check your project access, available modules, partition limits, and resource needs before submitting. Validate on a small COSMOS pilot first; the full workflow has not been tested end-to-end on COSMOS.
