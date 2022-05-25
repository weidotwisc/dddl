/*
 * MicroDriver.cpp
 *
 *  Created on: Feb 27, 2020
 *      Author: weiz
 */

#include <iostream>
#include <sstream>
#include <stdlib.h>
#include <mpi.h>
#include "MicroBench.h"
#include "P2PHalf.h"
#include "P2PChunk.h"
#include "NCCL.h"
#include "NCCL_DPSGD.h"
#include "../utils/CommUtils.h"


int main(int argc, char **argv){
	dlcomm::MicroBench *bench;
	if(argc != 4){
		fprintf(stderr, "MicroDriver bench_id iters num_megabytes !\n");
		fprintf(stderr, "bench_id:{0:nccl}{1:half_fixed}{2:half_alternating}{3:half_randomization}{4:whole_fixed}{5:whole_randomization}\n");
		exit(-1);
	}else{
		int benchID = atoi(argv[1]);
		int iters= atoi(argv[2]);
		int nbytes = atoi(argv[3])*1e6;
		dlcomm::CommUtils::init_mpi();
		int rank = dlcomm::CommUtils::getRank();
		int worldSize = dlcomm::CommUtils::getWorldSize();
		printf("benchID %d iters %d nbytes %d rank %d worldSize %d\n", benchID, iters, nbytes, rank, worldSize);
		switch(benchID){
		case 0:
			bench = new dlcomm::NCCL(rank, worldSize,nbytes);
			break;
		case 1:
			bench= new dlcomm::P2PHalf(rank, worldSize,nbytes, FIXED_COMM_PATTERN);
			break;
		case 2:
			bench= new dlcomm::P2PHalf(rank, worldSize,nbytes, ALTERNATING_COMM_PATTERN);
			break;
		case 3:
			bench= new dlcomm::P2PHalf(rank, worldSize,nbytes, RANDOM_COMM_PATTERN);
			break;
		case 4:
			bench= new dlcomm::P2PHalf(rank, worldSize,nbytes, WORST_COMM_PATTERN);
			break;
		case 11:
			bench = new dlcomm::P2PChunk(rank, worldSize,nbytes, FIXED_COMM_PATTERN);
			break;
		case 12:
			bench = new dlcomm::P2PChunk(rank, worldSize,nbytes, ALTERNATING_COMM_PATTERN);
			break;
		case 13:
			bench = new dlcomm::P2PChunk(rank, worldSize,nbytes, RANDOM_COMM_PATTERN);
			break;
		case 14:
			bench = new dlcomm::P2PChunk(rank, worldSize,nbytes, WORST_COMM_PATTERN);
			break;
		case 21:
			bench = new dlcomm::NCCL_DPSGD(rank, worldSize,nbytes);
			break;
		default:
			fprintf(stderr, "unknown bench ID! \n");
			exit(-1);
		}

		int i = 0;
		for(; i < iters; ++i){
			bench->run();
		}
		
		std::stringstream ss;
		int gpuPerHost = dlcomm::CommUtils::getLocalWorldSize();
		int numHosts = worldSize/gpuPerHost;
		ss<<"bench_"<<benchID<<"_iters_"<<iters<<"_mb_"<<(nbytes/1e6)<<"_"<<gpuPerHost<<"x"<<numHosts<<".log";
		const std::string& tmp = ss.str();
		bench->report(tmp.c_str());
		delete bench; // 2020-07-13 if we don't delete bench mpi_finalize will not be happy , probably gcc 8 and cuda 10 gets really strict here
		dlcomm::CommUtils::finalize_mpi();
	}
}
