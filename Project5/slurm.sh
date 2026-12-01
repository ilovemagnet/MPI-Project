#!/bin/bash
#SBATCH --output=G3_%j.out
#SBATCH --partition=short-96core-shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=00:05:00

module load mpich/gcc/3.4.2


#mpicc -O3 -Wall -Wextra method1.c -o method1 -lm
mpicc -O3 -Wall -Wextra my_G3_bcast.c -o my_G3_bcast


export UCX_TLS=tcp,self

mpirun -np 64 ./my_G3_bcast > my_G3_bcast_10-E7_3.txt


