#!/bin/bash
#SBATCH --output=method1_%j.out
#SBATCH --partition=short-96core-shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --time=00:02:00

module load mpich/gcc/3.4.2


mpicc -O3 -Wall -Wextra method1.c -o method1 -lm


export UCX_TLS=tcp,self

mpirun -np 16 ./method1 360000


