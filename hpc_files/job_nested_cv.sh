#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=01:00:00
#SBATCH --job-name=alpha_nestedCV
#SBATCH --output=res_nestedCV-%j.out
#SBATCH --error=python_nestedCV-%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ilumpy

echo "Inicio: $(date)"
echo "No: $(hostname)"
echo "CPUs disponiveis: $SLURM_CPUS_PER_TASK"

# Executa e manda os prints direto para o arquivo res_nestedCV-%j.out
python -u nestedCV.py

echo "Fim: $(date)"
