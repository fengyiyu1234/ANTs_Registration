#!/bin/bash
# One task per sample in the config (0-15). From the repo root:
#   sbatch stats/tsc_ctx/extract.slurm
# When all tasks are done:  python -m stats.tsc_ctx.run_stats --config stats/configs/tsc_ctx.yaml
#SBATCH --job-name=tsc_ctx
#SBATCH --array=0-15%8
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --partition=compute_partners
#SBATCH --account=lsmsmart_cpu
#SBATCH --qos=short
#SBATCH --output=/rsstu/users/t/tekaeser/Chlamydia/Fengyi/stats/_slurm_logs/tsc_ctx_%A_%a.out
cd /rsstu/users/a/agrinba/DeepDesign/Fengyi/Registration_ants || exit 1
PY=/rsstu/users/a/agrinba/DeepDesign/Fengyi/miniconda3/envs/antsreg/bin/python
CONFIG="${CONFIG:-stats/configs/tsc_ctx.yaml}"
$PY -m stats.tsc_ctx.extract --config "$CONFIG" --index "$SLURM_ARRAY_TASK_ID" &&
$PY -m stats.tsc_ctx.channel_offset --config "$CONFIG" --index "$SLURM_ARRAY_TASK_ID"
