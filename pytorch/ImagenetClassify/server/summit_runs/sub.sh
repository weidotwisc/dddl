#!/bin/bash

#BSUB -P CSC366
#BSUB -J name_test
#BSUB -o name_test.o%J
#BSUB -W 10
#BSUB -nnodes 1

#Save the hostname of the compute node in a file
jsrun -n 1 echo login2 > test_file
jsrun -n 1 echo "HELLO WORLD" > test_file 
	
