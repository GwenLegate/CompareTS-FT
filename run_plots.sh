#!/bin/bash
#SBATCH --job-name=plot-deltas
#SBATCH --output=/network/scratch/g/gwendolyne.legate/logs/plot-deltas-%j.out
#SBATCH --error=/network/scratch/g/gwendolyne.legate/logs/plot-deltas-%j.err
#SBATCH --time=0:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
#SBATCH --partition=long-cpu

mkdir -p /network/scratch/g/gwendolyne.legate/logs

module load python/3.10
source /network/scratch/g/gwendolyne.legate/CompareTS-FT/venv/bin/activate

cd /network/scratch/g/gwendolyne.legate/CompareTS-FT/

python plot_deltas.py