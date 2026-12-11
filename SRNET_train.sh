#!/bin/bash
#SBATCH --job-name=SRNET_TEST
#SBATCH --partition=gpu-a100,gpu-l40s,gpu-v100,gpu-pro6000,gpu-p100,gpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out

# Usage:
#   sbatch SRNET_test_all.sh              -> tests all three models
#   sbatch SRNET_test_all.sh TRPSteg-L    -> tests one model
if [ -n "$1" ]; then
  export MODEL="$1"
  echo "MODEL = $MODEL"
else
  unset MODEL
  echo "MODEL = all"
fi

source /scratch/p522p287/ENV/bin/activate
module load python/3.10.14


#python3 -u train.py
python3 -u test_all.py