#!/bin/bash
#SBATCH --job-name=compare-ft-delta
#SBATCH --output=/network/scratch/g/gwendolyne.legate/logs/compare-ft-delta-%j.out
#SBATCH --error=/network/scratch/g/gwendolyne.legate/logs/compare-ft-delta-%j.err
#SBATCH --time=1:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --partition=long

mkdir -p /network/scratch/g/gwendolyne.legate/logs

export HF_TOKEN="your_hf_token_here"

module load python/3.10
source /network/scratch/g/gwendolyne.legate/CompareTS-FT/venv/bin/activate

cd /network/scratch/g/gwendolyne.legate/CompareTS-FT/

python main.py