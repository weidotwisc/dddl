/*
 * NCCL.cpp
 *
 *  Created on: Feb 28, 2020
 *      Author: weiz
 */

#include "NCCL.h"
#include "../cuda/CudaUtils.h"
#include "../utils/CommUtils.h"
#include <stdlib.h>
#include<mpi.h>
#include <vector>
namespace dlcomm {
#define CUDACHECK(cmd) do {                         \
  cudaError_t e = cmd;                              \
  if( e != cudaSuccess ) {                          \
    printf("Cuda failure %s:%d '%s'\n",             \
        __FILE__,__LINE__,cudaGetErrorString(e));   \
    exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)

#define NCCLCHECK(cmd) do {                         \
  ncclResult_t r = cmd;                             \
  if (r!= ncclSuccess) {                            \
    printf("NCCL failure %s:%d '%s'\n",             \
        __FILE__,__LINE__,ncclGetErrorString(r));   \
    exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)

NCCL::NCCL() {
	// TODO Auto-generated constructor stub

}

NCCL::NCCL(int rank, int worldSize, int nBytes):MicroBench(rank, worldSize, nBytes){
	initMemory();
	initNCCLRelated();
	allreduceTimer = new Timer(std::string("allreduce"), rank);
}

void NCCL::initMemory(){
	CudaUtils::mycudaMallocHost(&(this->cpu_buf), nbytes);
	srand(time(0));
	int i=0;
	for(; i < nElems; ++i){
		cpu_buf[i] = float(rand())/float(RAND_MAX);
	}
	CudaUtils::mycudaMalloc(&(this->gpu_buf), nbytes);
	CudaUtils::memcpyHost2Device(gpu_buf, cpu_buf, nbytes);
}

void NCCL::initNCCLRelated(){
	CUDACHECK(cudaStreamCreate(&ncclStream));
	if (rank==0) {
		NCCLCHECK(ncclGetUniqueId(&ncclID));
	}
	MPI_Bcast(&ncclID, sizeof(ncclID), MPI_BYTE, 0, MPI_COMM_WORLD);              // nccl-id ties ranks together
	NCCLCHECK(ncclCommInitRank(&ncclComm,worldSize,ncclID,rank));                             // make a communicator for the rank
}

void NCCL::run(){
	allreduceTimer->tic();
	NCCLCHECK(ncclAllReduce(gpu_buf, gpu_buf, nElems,ncclFloat32, ncclSum, ncclComm, ncclStream));
	CUDACHECK(cudaStreamSynchronize(ncclStream)); // weiz 2020-02-28 synchronize on stream
	allreduceTimer->toc();
}

void NCCL::report(const char * logFileName){
	std::vector<Timer*> timers;
	timers.push_back(allreduceTimer);
	CommUtils::collectTimers(timers, logFileName);
}

NCCL::~NCCL() {
	// TODO Auto-generated destructor stub
  CudaUtils::mycudaFreeHost(cpu_buf);
  CudaUtils::mycudaFree(gpu_buf);
}

} /* namespace dlcomm */
