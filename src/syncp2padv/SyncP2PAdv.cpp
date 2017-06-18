/*
 * SyncP2PAdv.cpp
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#include "SyncP2PAdv.h"

namespace dlcomm {

SyncP2PAdv::SyncP2PAdv(int _rank, int _worldSize, int _elemNum) :rank(_rank),
		worldSize(_worldSize),elemNum(_elemNum){
	leftRank = (_rank + _worldSize - 1) % _worldSize;
	rightRank = (_rank + 1) % _worldSize;
	// allocate memory
	elemSz = _elemNum *  sizeof(float);
	this->sendBuf1 = new float[_elemNum];
	this->sendBuf2 = new float[_elemNum];
	this->recvBuf1 = new float[_elemNum];
	this->recvBuf2 = new float[_elemNum];
	this->wBuf = new float[_elemNum];

	initMPIRelated();

}

// we will need a better communicator scheme
void SyncP2PAdv::initMPIRelated(){
  //array_of_requests = new MPI_Request[4];
	s1Request = &array_of_requests[0];
	s2Request = &array_of_requests[1];
	r1Request = &array_of_requests[2];
	r2Request = &array_of_requests[3];
	dType = MPI_FLOAT;
	s1Comm = MPI_COMM_WORLD;
	s1Tag = rank;
	s2Comm = MPI_COMM_WORLD;
	s2Tag= rank;
	r1Comm = MPI_COMM_WORLD;
	r1Tag = leftRank;
	r2Comm = MPI_COMM_WORLD;
	r2Tag = rightRank;

}

void SyncP2PAdv::pushWeights(float *weights){

}

void SyncP2PAdv::pullWeights(float *weights){

}

SyncP2PAdv::~SyncP2PAdv() {
	// TODO Auto-generated destructor stub
}

} /* namespace dlcomm */
