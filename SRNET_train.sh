#!/bin/bash
#SBATCH --job-name=SRNET
#SBATCH --partition=gpu-a100,gpu-l40s,gpu-v100,gpu-pro6000,gpu-p100,gpu-small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
if [ -z "$1" ]; then
  echo "Give the model folder name: sbatch SRNET_run.sh TRPSteg-L"; exit 1
fi
export MODEL="$1"
echo "MODEL = $MODEL"

source /scratch/p522p287/ENV/bin/activate
module load python/3.10.14

python3 -u train.py
python3 -u test.py