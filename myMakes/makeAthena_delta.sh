#!/bin/bash
#SBATCH --mem=30g  #<- 256GB per node, 128 cores per node
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128  # <- match to OMP_NUM_THREADS
#SBATCH --partition=cpu
#SBATCH --account=bdru-delta-cpu    # <- match to a "Project" returned by the "accounts" command
#SBATCH --job-name=ath_make
#SBATCH --time=00:05:00      # hh:mm:ss for the job
#SBATCH -e slurm-%j.err
#SBATCH -o slurm-%j.out


cd /u/roark/athena-roark/
module reset # drop modules and explicitly load the ones needed
             # (good job metadata and reproducibility)
             # $WORK and $SCRATCH are now set
module load cray-mpich cray-hdf5-parallel fftw

if [[ ${SLURM_RESTART_COUNT:-0} -eq 0 ]]; then
    make clean
    make clean
fi

# sh myConfs/cr_icm_delta.sh
sh myConfs/real_grav_delta.sh

make -j 16
