#!/bin/bash
# ONE-TIME SETUP on Wulver. Run these lines on the LOGIN node, one by one:
#     bash experiments/wulver/setup_wulver.sh
#
# What it does:
#   1. creates a Python environment called "ds677" with the packages we need
#   2. downloads the model and the dataset ONCE, so the batch jobs can use them
#      (compute nodes may not have internet, so we download here first)

module load Miniforge3
source "$(conda info --base)/etc/profile.d/conda.sh"

# 1. create the environment (skip this if it already exists)
conda create -y --name ds677 python=3.11
conda activate ds677

# CPU version of PyTorch is enough (the model is small) and much smaller to install
python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-cache-dir -r requirements.txt

# 2. download the model and dataset into the cache
python experiments/wulver/download_data.py

echo "Setup finished."
