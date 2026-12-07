#!/bin/bash
#SBATCH --job-name=OceanOSSE_eORCA025_ERA5v1
#SBATCH --partition=test
#SBATCH --time=00:20:00
#SBATCH --ntasks-per-core=1
#SBATCH --ntasks-per-node=64
#SBATCH --ntasks-per-socket=32
#SBATCH --nodes=1

# ==============================================================
# run_example_eORCA025_ERA5v1.slurm
#
# Description: SLURM script to run OceanOSSE eORCA025 ERA5v1
# example monthly analysis for 2020.
#
# Created By: Ollie Tooth (oliver.tooth@noc.ac.uk)
# Created On: 2026-11-10
#
# ==============================================================
set -euo pipefail

# -- Python Environment -- #
# Define pixi environment:
manifest_path=/dssgfs01/working/otooth/Software/OceanOSSE/pixi.toml
env=dev

# -- Run OceanOSSE Example -- #
echo "In Progress: Running OceanOSSE eORCA025 ERA5v1..."

pixi run --manifest-path "$manifest_path" -e "$env" OceanOSSE run /dssgfs01/working/otooth/Software/OceanOSSE/examples/example_eORCA025_ERA5v1_config.toml

echo "Completed: OceanOSSE eORCA025 ERA5v1."
