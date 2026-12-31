#!/bin/bash
#SBATCH --job-name=stvcr-env
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=/data-master/runs/2026-12-31-follicle-overview/logs/env_%j.txt
# Creates /data-master/conda/envs/stvcr. Refuses to touch an existing one.
set -e
P=/data-master/conda/envs/stvcr; REPO=/data-master/code/stVCR_implementation
[ -e $P ] && { echo "$P already exists"; exit 1; }
/data-master/conda/bin/conda create -y -q -p $P -c conda-forge --override-channels python=3.10 pip
$P/bin/pip install --no-cache-dir -q -r $REPO/env/requirements.txt
cd $REPO/src && $P/bin/python -c "import stvcr, torch; print('stvcr imports, torch', torch.__version__)"
$P/bin/pip freeze > $REPO/env/requirements.lock.txt
du -sh $P
