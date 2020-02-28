/*
 * MicroDriver.cpp
 *
 *  Created on: Feb 27, 2020
 *      Author: weiz
 */

#include <iostream>
#include <stdlib.h>
#include <mpi.h>
#include "MicroBench.h"
#include "P2PHalf.h"
#include "../utils/CommUtils.h"
void init_mpi(){
	int pr;
	if (MPI_Initialized(&pr)!=MPI_SUCCESS) {
		fprintf(stderr," Failed to execute MPI_Initialized!, Aborting ...\n");
		abort();
	}
	if (pr!=0) return;
	if (MPI_Init_thread(0, 0,MPI_THREAD_MULTIPLE,&pr)!=MPI_SUCCESS) {
		fprintf(stderr," Failed to execute MPI_Init_thread!, Aborting ...\n");
		abort();
	}
	if (pr>=MPI_THREAD_SERIALIZED) {} else {
		fprintf(stderr," ERROR: MPI_THREAD_SERIALIZED not supported\n");
		exit(8);
	}
	if (pr>=MPI_THREAD_MULTIPLE) {} else {
		fprintf(stderr," Warning: MPI_THREAD_MULTIPLE not supported\n");
	}
	printf("MPI THREAD MULTI THREAD MODE \n");
}

int main(int argc, char **argv){
	dlcomm::MicroBench *mb;
	if(argc != 4){
		fprintf(stderr, "MicroDriver bench_id iters num_bytes!\n");
		fprintf(stderr, "bench_id:{0:nccl}{1:half_fixed}{2:half_alternating}{3:half_randomization}{4:whole_fixed}{5:whole_randomization}\n");
		exit(-1);
	}else{
		int iters= atoi(argv[2]);
		int nbytes = atoi(argv[3]);
		init_mpi();
		int rank=0, worldSize=0;
		MPI_Comm_rank(MPI_COMM_WORLD,&rank);
		MPI_Comm_size(MPI_COMM_WORLD,&worldSize);
		mb = new dlcomm::P2PHalf(rank, worldSize,nbytes, FIXED_COMM_PATTERN);
		int i = 0;
		for(; i < iters; ++i){
			mb->run();
		}
		MPI_Finalize();
	}
}
