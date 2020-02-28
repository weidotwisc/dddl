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
#include "NCCL.h"
#include "../utils/CommUtils.h"


int main(int argc, char **argv){
	dlcomm::MicroBench *bench;
	if(argc != 4){
		fprintf(stderr, "MicroDriver bench_id iters num_bytes!\n");
		fprintf(stderr, "bench_id:{0:nccl}{1:half_fixed}{2:half_alternating}{3:half_randomization}{4:whole_fixed}{5:whole_randomization}\n");
		exit(-1);
	}else{
		int benchID = atoi(argv[1]);
		int iters= atoi(argv[2]);
		int nbytes = atoi(argv[3]);
		dlcomm::CommUtils::init_mpi();
		int rank = dlcomm::CommUtils::getRank();
		int worldSize = dlcomm::CommUtils::getWorldSize();

		switch(benchID){
		case 0:
			bench = new dlcomm::NCCL(rank, worldSize,nbytes);
			break;
		case 1:
			bench= new dlcomm::P2PHalf(rank, worldSize,nbytes, FIXED_COMM_PATTERN);
			break;
		default:
			fprintf(stderr, "unknown bench ID! \n");
			exit(-1);
		}

		int i = 0;
		for(; i < iters; ++i){
			bench->run();
		}
		dlcomm::CommUtils::finalize_mpi();
	}
}
