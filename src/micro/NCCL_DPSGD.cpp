/*
 * NCCL.cpp
 *
 *  Created on: Feb 28, 2020
 *      Author: weiz
 */

#include "NCCL_DPSGD.h"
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

NCCL_DPSGD::NCCL_DPSGD() {
	// TODO Auto-generated constructor stub

}

NCCL_DPSGD::NCCL_DPSGD(int rank, int worldSize, int nBytes):MicroBench(rank, worldSize, nBytes){
	initMemory();
	initNCCLRelated();
	allreduceTimer = new Timer(std::string("allreduce"), rank);
}

void NCCL_DPSGD::initMemory(){
	CudaUtils::mycudaMallocHost(&(this->cpu_buf), nbytes);
	srand(time(0));
	int i=0;
	for(; i < nElems; ++i){
		cpu_buf[i] = float(rand())/float(RAND_MAX);
	}
	CudaUtils::mycudaMalloc(&(this->gpu_buf), nbytes);
	CudaUtils::memcpyHost2Device(gpu_buf, cpu_buf, nbytes);
}

void NCCL_DPSGD::initNCCLRelated(){
	CUDACHECK(cudaStreamCreate(&ncclStream));
	if (rank%2==1) {
		NCCLCHECK(ncclGetUniqueId(&ncclID));
	}

	int groups = worldSize / 2;
	int color = ((rank+1)%worldSize) / 2; // TODO
	MPI_Comm grp_comm;
	MPI_Comm_split(MPI_COMM_WORLD, color, rank, &grp_comm);
	int local_rank = 0;
	int local_size = 0 ;
	MPI_Comm_rank(grp_comm, &local_rank);
	MPI_Comm_size(grp_comm, &local_size);
	printf("wr: %d, lr: %d, color: %d\n", rank, local_rank, color);
	MPI_Bcast(&ncclID, sizeof(ncclID), MPI_BYTE, 0, grp_comm);              // nccl-id ties ranks together
	NCCLCHECK(ncclCommInitRank(&ncclComm,2,ncclID,(rank+1)%2));                             // weiz 2022-05-04 make a communicator for the rank
	printf("rank %d finishes \n", rank);
}

void NCCL_DPSGD::run(){
	allreduceTimer->tic();
	NCCLCHECK(ncclAllReduce(gpu_buf, gpu_buf, nElems,ncclFloat32, ncclSum, ncclComm, ncclStream));
	CUDACHECK(cudaStreamSynchronize(ncclStream)); // weiz 2020-02-28 synchronize on stream
	allreduceTimer->toc();
}

void NCCL_DPSGD::report(const char * logFileName){
	std::vector<Timer*> timers;
	timers.push_back(allreduceTimer);
	CommUtils::collectTimers(timers, logFileName);
}

NCCL_DPSGD::~NCCL_DPSGD() {
	// TODO Auto-generated destructor stub
  CudaUtils::mycudaFreeHost(cpu_buf);
  CudaUtils::mycudaFree(gpu_buf);
}

} /* namespace dlcomm */
