#!/bin/bash
#SBATCH --job-name=lightning_test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --constraint=v100

LOG_DIR="logs/${SLURM_JOB_NAME}-${SLURM_JOB_ID}/"

source /ibex/user/$USER/miniforge/etc/profile.d/conda.sh
module load cuda/12.4.1
conda activate lightning-tests
mkdir -p $LOG_DIR

python test.py ${LOG_DIR}/result.txt

echo "ended job"
