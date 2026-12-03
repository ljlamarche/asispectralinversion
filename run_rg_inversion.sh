#!/bin/bash -l

#SBATCH --job-name=gneiss_rg
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=gneiss-%j.log

# Stop if a command fails
set -euo pipefail

# Go to the project directory
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}"

# Avoid extra CPU threads inside each worker
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Use the existing Conda environment
PYTHON_BIN="${PYTHON_BIN:-$HOME/.conda/envs/gneiss-rg/bin/python}"

# Check that Python exists
if [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: Python environment not found: $PYTHON_BIN"
    exit 1
fi

# Print job information
echo "Starting GNEISS RG inversion"
echo "Node: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Start: $(date)"

# Run your Python script
"$PYTHON_BIN" -u gneiss_rg.py

echo "Finished: $(date)"
