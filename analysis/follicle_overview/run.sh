#!/bin/bash
#SBATCH --partition=standard
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=/data-master/runs/2026-12-31-follicle-overview/logs/%x_%j.txt
# usage: sbatch --job-name=<script> run.sh <script>.py    (commit and push first)
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MPLBACKEND=Agg NUMBA_CACHE_DIR=/tmp/numba_$SLURM_JOB_ID
cd /data-master/code/stVCR_implementation/analysis/follicle_overview
echo "commit $(git rev-parse --short HEAD)"
exec ${PY:-/data-master/conda/envs/stvcr/bin/python} -W ignore "$@"
