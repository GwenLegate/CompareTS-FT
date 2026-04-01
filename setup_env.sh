#!/bin/bash
# Run once on the login node to create the venv for CompareTS-FT
module load python/3.10

python -m venv /network/scratch/g/gwendolyne.legate/CompareTS-FT/venv

source /network/scratch/g/gwendolyne.legate/CompareTS-FT/venv/bin/activate

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers huggingface_hub

echo "Done. Venv at /network/scratch/g/gwendolyne.legate/CompareTS-FT/venv"