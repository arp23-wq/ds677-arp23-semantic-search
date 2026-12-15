#!/bin/bash
#SBATCH --job-name=typo_sweep
#SBATCH --output=experiments/wulver/logs/typo_%A_%a.out
#SBATCH --account=2026-fall-ds-677-ikoutis-arp23
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --array=0-4

# PERTURBATION STUDY as a Slurm ARRAY job:
# Slurm starts 5 small jobs at once. Each job gets a number (0 to 4)
# in SLURM_ARRAY_TASK_ID, and runs ONE typo rate.
#
# Submit from the main project folder (after main_job.sh has finished):
#     sbatch experiments/wulver/perturbation_job.sh

RATES=(0.0 0.1 0.2 0.3 0.5)
RATE=${RATES[$SLURM_ARRAY_TASK_ID]}

module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ds677

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "Task $SLURM_ARRAY_TASK_ID: typo rate $RATE on node $(hostname) at $(date)"
python experiments/run_perturbation.py --rate $RATE
echo "Finished at $(date)"
