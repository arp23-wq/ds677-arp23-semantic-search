#!/bin/bash
#SBATCH --job-name=main_experiment
#SBATCH --output=experiments/wulver/logs/main_%j.out
#SBATCH --account=2026-fall-ds-677-ikoutis-arp23
#SBATCH --partition=course
#SBATCH --qos=course
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

# MAIN EXPERIMENT: BM25 baseline (tuned) + model + replication.
# Submit from the main project folder:   sbatch experiments/wulver/main_job.sh

module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ds677

# use the model and data already downloaded by setup_wulver.sh
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "Started on node: $(hostname) at $(date)"
python experiments/run_main.py
python experiments/analyze_queries.py
echo "Finished at $(date)"
