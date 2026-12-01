#!/bin/bash
#SBATCH --output=G3_%j.out
#SBATCH --partition=short-96core-shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=00:05:00

module load mpich/gcc/3.4.2


#mpicc -O3 -Wall -Wextra method1.c -o method1 -lm
mpicc -O3 -Wall -Wextra g3_pipeline.c -o g3_pipeline_A


export UCX_TLS=tcp,self

mpirun -np 64 ./g3_pipeline_A > g3_pipeline_10E7_A.txt


