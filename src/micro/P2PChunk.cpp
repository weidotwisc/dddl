/*
 * P2PChunk.cpp
 *
 *  Created on: Mar 17, 2020
 *      Author: weiz
 */

#include "P2PChunk.h"
#include "../utils/CommUtils.h"
#include "../cuda/CudaUtils.h"
#include <vector>
namespace dlcomm {

P2PChunk::P2PChunk() :MicroBench() {
	// TODO Auto-generated constructor stub

}



P2PChunk::P2PChunk(int rank, int worldSize, int nBytes, int commPattern): MicroBench(rank, worldSize, nBytes), 
commPattern(commPattern), iters(0){
	num_chunks = 1;
	char *chunkVal = getenv("DLCOMM_CHUNK");
	if(chunkVal != NULL){
		num_chunks = atoi(chunkVal);
	}
	chunk_ptr_offset=nBytes/num_chunks;
	initMemory();
	initMPIRelated();
	initTimers();
}

/**
 * init gpu , cpu memory
 */
void P2PChunk::initMemory(){
	CudaUtils::mycudaMallocHost(&(this->cpu_buf), nbytes);
	srand(time(0));
	int i=0;
	for(; i < nElems; ++i){
		cpu_buf[i] = float(rand())/float(RAND_MAX);
	}
	//CudaUtils::mycudaMalloc(&(this->snd_buf_1), nbytes);
	//CudaUtils::mycudaMalloc(&(this->recv_buf_1), nbytes);
	CudaUtils::mycudaMallocHost(&(this->snd_buf_1), nbytes);
	CudaUtils::mycudaMallocHost(&(this->recv_buf_1), nbytes);

}

// we may need a better communicator scheme
void P2PChunk::initMPIRelated() {
	array_of_requests_snd = new MPI_Request[num_chunks];
	array_of_requests_recv = new MPI_Request[num_chunks];
	array_of_statuses_snd = new MPI_Status[num_chunks];
	array_of_statuses_recv = new MPI_Status[num_chunks];
  s1Request = &array_of_requests_snd[0];
  r1Request = &array_of_requests_recv[0];
  dType = MPI_FLOAT;
  s1Comm = MPI_COMM_WORLD;
  s1Tag = rank;
  r1Comm = MPI_COMM_WORLD;
  CommUtils::pickANeighbor(rank, worldSize, &neighborRank, commPattern, 0); // 0 is the iters
  r1Tag = neighborRank; //
}

void P2PChunk::initTimers(){
	commTimer = new Timer(std::string("comm"), rank);
}

void P2PChunk::run(){
	runComm();
	iters++;
}



void P2PChunk::runComm(){
	commTimer->tic();
	CommUtils::pickANeighbor(rank, worldSize, &neighborRank, commPattern, iters);
	r1Tag = neighborRank;
	int i = 0;
	for(i=0; i < num_chunks; ++i){
		r1Request=&array_of_requests_recv[i];
		//MPI_Irecv(recv_buf_1+i*chunk_ptr_offset, nElems/num_chunks, dType, neighborRank, r1Tag, r1Comm, array_of_requests_recv+i);
MPI_Irecv(recv_buf_1, nElems/num_chunks, dType, neighborRank, r1Tag, r1Comm, array_of_requests_recv+i);
//printf("rank %d irecv at %p w/ cnt %d\n", rank, recv_buf_1+i*chunk_ptr_offset,  nElems/num_chunks);
	}
	for(i=0; i < num_chunks; ++i){
		s1Request = &array_of_requests_snd[i];
MPI_Isend(snd_buf_1, nElems/num_chunks, dType, neighborRank, s1Tag, s1Comm, array_of_requests_snd+i);
		//MPI_Isend(snd_buf_1+i*chunk_ptr_offset, nElems/num_chunks, dType, neighborRank, s1Tag, s1Comm, array_of_requests_snd+i);
		//printf("rank %d isend at %p w/ cnt %d\n", rank, snd_buf_1+i*chunk_ptr_offset,  nElems/num_chunks);
	}
	//printf("rank %d abt to waitall on isnds \n", rank);
	MPI_Waitall(num_chunks, array_of_requests_snd, array_of_statuses_snd);
	//printf("rank %d waitall on isnds \n", rank);
	//printf("rank %d abt to waitall on irecvs \n", rank);
	MPI_Waitall(num_chunks, array_of_requests_recv, array_of_statuses_recv);
	//printf("rank %d waitall on irecvs \n", rank);
	commTimer->toc();
}




void P2PChunk::report(const char *logFileName){
	std::vector<Timer*> timers;
	timers.push_back(commTimer);
	CommUtils::collectTimers(timers, logFileName);
}

P2PChunk::~P2PChunk() {
	// TODO Auto-generated destructor stub
}

} /* namespace dlcomm */
