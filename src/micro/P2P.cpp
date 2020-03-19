/*
 * P2P.cpp
 *
 *  Created on: Mar 17, 2020
 *      Author: weiz
 */

#include "P2P.h"
#include "../utils/CommUtils.h"
#include "../cuda/CudaUtils.h"
#include <vector>
namespace dlcomm {

P2P::P2P() :MicroBench() {
	// TODO Auto-generated constructor stub

}



P2P::P2P(int rank, int worldSize, int nBytes, int commPattern): MicroBench(rank, worldSize, nBytes), commPattern(commPattern), iters(0){
	initMemory();
	initMPIRelated();
	initTimers();
}

/**
 * init gpu , cpu memory
 */
void P2P::initMemory(){
	CudaUtils::mycudaMallocHost(&(this->cpu_buf), nbytes);
	srand(time(0));
	int i=0;
	for(; i < nElems; ++i){
		cpu_buf[i] = float(rand())/float(RAND_MAX);
	}
	CudaUtils::mycudaMallocHost(&(this->snd_buf_1), nbytes);
	CudaUtils::mycudaMallocHost(&(this->recv_buf_1), nbytes);

}

// we may need a better communicator scheme
void P2P::initMPIRelated() {
  s1Request = &array_of_requests[0];
  r1Request = &array_of_requests[1];
  dType = MPI_FLOAT;
  s1Comm = MPI_COMM_WORLD;
  s1Tag = rank;
  r1Comm = MPI_COMM_WORLD;
  CommUtils::pickANeighbor(rank, worldSize, &neighborRank, commPattern, 0); // 0 is the iters
  r1Tag = neighborRank; //
}

void P2P::initTimers(){
	commTimer = new Timer(std::string("comm"), rank);
}

void P2P::run(){
	runComm();
	iters++;
}



void P2P::runComm(){
	commTimer->tic();
	CommUtils::pickANeighbor(rank, worldSize, &neighborRank, commPattern, iters);
	r1Tag = neighborRank;
	MPI_Irecv(recv_buf_1, nElems, dType, neighborRank, r1Tag, r1Comm, r1Request);
	MPI_Isend(snd_buf_1, nElems, dType, neighborRank, s1Tag, s1Comm, s1Request);
	MPI_Waitall(2, array_of_requests, array_of_statuses);
	commTimer->toc();
}




void P2P::report(const char *logFileName){
	std::vector<Timer*> timers;
	timers.push_back(commTimer);
	CommUtils::collectTimers(timers, logFileName);
}

P2P::~P2P() {
	// TODO Auto-generated destructor stub
}

} /* namespace dlcomm */
