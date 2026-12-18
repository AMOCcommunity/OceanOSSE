#!/bin/bash
#SBATCH --job-name=OceanOSSE_N_ref_eORCA025_ERA5v1
#SBATCH --partition=compute
#SBATCH --time=01:20:00
##SBATCH --ntasks-per-core=1
##SBATCH --ntasks-per-node=64
##SBATCH --ntasks-per-socket=32
#SBATCH --mem=0
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64


# ==============================================================
# run_eORCA025_ERA5v1_osse.slurm
#
# Description: SLURM script to run OceanOSSE eORCA025 ERA5v1
# example monthly analysis for 2015.
#
# Created By: Ollie Tooth (oliver.tooth@noc.ac.uk)
# Created On: 2026-11-10
#
# ==============================================================
set -euo pipefail

# -- Python Environment -- #
# Define Pixi Environment:
manifest_path=/dssgfs01/working/atb299/OceanOSSE/pixi.toml
env=dev

# -- OceanOSSE Inputs -- #
root_path=/dssgfs01/working/atb299/OceanOSSE/examples/eORCA025_ERA5v1
#config_path=$root_path/eORCA025_ERA5v1_N_ref_kriging_config.toml
config_path=$root_path/eORCA025_ERA5v1_N_ref_kriging_persist_config.toml
log_path=$root_path/logs/eorca025_era5v1_n3500_r1.log

# -- Run OceanOSSE Example -- #
echo "In Progress: Running OceanOSSE eORCA025 ERA5v1..."

pixi run --manifest-path "$manifest_path" -e "$env" OceanOSSE run "$config_path" --log "$log_path"

echo "Completed: OceanOSSE eORCA025 ERA5v1."
