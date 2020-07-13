/*
 * P2PHalf.cpp
 *
 *  Created on: Feb 24, 2020
 *      Author: weiz
 */

#include "P2PHalf.h"
#include "../utils/CommUtils.h"
#include "../cuda/CudaUtils.h"
#include <vector>
namespace dlcomm {

P2PHalf::P2PHalf() :MicroBench(){

}

P2PHalf::P2PHalf(int rank, int worldSize, int nBytes, int commPattern): MicroBench(rank, worldSize, nBytes), commPattern(commPattern), iters(0){
	initMemory();
	initMPIRelated();
	initTimers();
}

/**
 * init gpu , cpu memory
 */
void P2PHalf::initMemory(){
	CudaUtils::mycudaMallocHost(&(this->cpu_buf), nbytes);
	srand(time(0));
	int i=0;
	for(; i < nElems; ++i){
		cpu_buf[i] = float(rand())/float(RAND_MAX);
	}
	CudaUtils::mycudaMalloc(&(this->gpu_buf), nbytes);
	CudaUtils::memcpyHost2Device(gpu_buf, cpu_buf, nbytes);
	CudaUtils::mycudaMallocHost(&(this->snd_buf_1), nbytes);
	CudaUtils::mycudaMallocHost(&(this->recv_buf_1), nbytes);

}

// we may need a better communicator scheme
void P2PHalf::initMPIRelated() {
  s1Request = &array_of_requests[0];
  r1Request = &array_of_requests[1];
  dType = MPI_FLOAT;
  s1Comm = MPI_COMM_WORLD;
  s1Tag = rank;
  r1Comm = MPI_COMM_WORLD;
  CommUtils::pickANeighbor(rank, worldSize, &neighborRank, commPattern, 0); // 0 is the iters
  r1Tag = neighborRank; //
}

void P2PHalf::initTimers(){
	d2hTimer = new Timer(std::string("d2h"), rank);
	commTimer = new Timer(std::string("comm"), rank);
	barrierTimer = new Timer(std::string("barrier"), rank);
	sumTimer = new Timer(std::string("sum"), rank);
	h2dTimer = new Timer (std::string("h2d"), rank);
}

void P2PHalf::run(){
	// step 1 d2h copy
	runD2HCpy();
	// step 2 comm
	runComm();
	//runBarrier();
	// step 3 sum
	runSum();
	// step 4 h2d copy
	runH2DCpy();
	iters++;
}

void P2PHalf::runD2HCpy(){
	d2hTimer->tic();
	CudaUtils::memcpyDevice2Host(snd_buf_1, gpu_buf, nbytes);
	d2hTimer->toc();
}

void P2PHalf::runComm(){
	commTimer->tic();
	CommUtils::pickANeighbor(rank, worldSize, &neighborRank, commPattern, iters);
	r1Tag = neighborRank;
	MPI_Irecv(recv_buf_1, nElems, dType, neighborRank, r1Tag, r1Comm, r1Request);
	MPI_Isend(snd_buf_1, nElems, dType, neighborRank, s1Tag, s1Comm, s1Request);
	MPI_Waitall(2, array_of_requests, array_of_statuses);
	commTimer->toc();
}

void P2PHalf::runBarrier(){
	barrierTimer->tic();
	MPI_Barrier(MPI_COMM_WORLD);
	barrierTimer->toc();
}

void P2PHalf::runSum(){
	sumTimer->tic();
#ifndef __APPLE__
#pragma omp parallel for
#endif
  for (int i = 0; i < nElems; ++i) {
    cpu_buf[i] = (snd_buf_1[i]+recv_buf_1[i]);
  }
  	  sumTimer->toc();
}

void P2PHalf::runH2DCpy(){
	h2dTimer->tic();
	CudaUtils::memcpyHost2Device(gpu_buf, cpu_buf, nbytes);
	h2dTimer->toc();
}


void P2PHalf::report(const char *logFileName){
	std::vector<Timer*> timers;
	timers.push_back(d2hTimer);
	timers.push_back(commTimer);
	//timers.push_back(barrierTimer);
	timers.push_back(sumTimer);
	timers.push_back(h2dTimer);
	CommUtils::collectTimers(timers, logFileName);
}


P2PHalf::~P2PHalf() {
	// TODO Auto-generated destructor stub
  CudaUtils::mycudaFreeHost(cpu_buf);
  CudaUtils::mycudaFree(gpu_buf);
  CudaUtils::mycudaFreeHost(snd_buf_1);
  CudaUtils::mycudaFreeHost(recv_buf_1);
}

} /* namespace dlcomm */
