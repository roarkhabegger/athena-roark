#!/bin/bash
#SBATCH --mem=32g  #<- 256GB per node, 128 cores per node
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=128
#SBATCH --cpus-per-task=1    # <- match to OMP_NUM_THREADS
#SBATCH --partition=cpu     
#SBATCH --account=bdru-delta-cpu    # <- match to a "Project" returned by the "accounts" command
#SBATCH --job-name=grav_tab
#SBATCH --time=12:00:00      # hh:mm:ss for the job
#SBATCH -e slurm-%j.err
#SBATCH -o slurm-%j.out



module reset # drop modules and explicitly load the ones needed
             # (good job metadata and reproducibility)
             # $WORK and $SCRATCH are now set
module load cray-mpich cray-hdf5-parallel fftw



srun athena -i athinput.realistic_grav -t 11:59:00 > out.log
