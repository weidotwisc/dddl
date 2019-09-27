/*
 * SyncP2PAdvHalf.cpp
 *
 *  Created on: Sept 25, 2019
 *      Author: weiz
 *      Only a pair of learners talk to each other, it is almost like wildfire! except learners proceed in a lock-step.
 *      a good simulator for wildfire! convergence
 */

#include <iostream>
#include <string.h>

#include "../cuda/CudaUtils.h"
#include "SyncP2PAdvHalf.h"
namespace dlcomm {

SyncP2PAdvHalf::SyncP2PAdvHalf(int _rank, int _worldSize, int _elemNum)
    : rank(_rank), worldSize(_worldSize), elemNum(_elemNum) {
	leftNeighborRank = (_rank+_worldSize-1)%_worldSize; // always assume N learners, where N%2==0 and N>=2 for syncp2padv
	rightNeighborRank = (_rank+1)%_worldSize;
	neighborRank=(_rank%2 ==0)?rightNeighborRank:leftNeighborRank;
	iters=0;
  // allocate memory
  elemSz = _elemNum * sizeof(float);
  this->sendBuf1 = new float[_elemNum];
  this->recvBuf1 = new float[_elemNum];
  this->wBuf = new float[_elemNum];
  initMPIRelated();
  initPthreadRelated();
  startCommThd();
}

// we will need a better communicator scheme
void SyncP2PAdvHalf::initMPIRelated() {
  // array_of_requests = new MPI_Request[4];
  s1Request = &array_of_requests[0];
  r1Request = &array_of_requests[1];
  dType = MPI_FLOAT;
  s1Comm = MPI_COMM_WORLD;
  s1Tag = rank;
  r1Comm = MPI_COMM_WORLD;
  r1Tag = neighborRank;
}

void SyncP2PAdvHalf::initPthreadRelated() {
  pthread_mutex_init(&(pushMtx), NULL);
  pthread_cond_init(&(pushCV), NULL);
  pthread_mutex_init(&(pullMtx), NULL);
  pthread_cond_init(&(pullCV), NULL);
  pushCnt = 0;
  pullCnt = 0;
}

/* push updates thread */

struct push_thd_args {
  SyncP2PAdvHalf *instance;
  int deviceID;
  push_thd_args(SyncP2PAdvHalf *_instance, int did) : instance(_instance), deviceID(did) {}
  ~push_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

void SyncP2PAdvHalf::_pushWeights() {
  memcpy(sendBuf1, wBuf, elemSz);

  // send to the neighbor
  MPI_Isend(sendBuf1, elemNum, dType, neighborRank, s1Tag, s1Comm, s1Request);

  int ackedNum = 0;
  int toAckNum = 2;
  while (ackedNum != toAckNum) {
    int idx;
    MPI_Status status;

    int err = MPI_Waitany(toAckNum, array_of_requests, &idx, &status);

    if (err != MPI_SUCCESS) {
      std::cerr << "SyncP2PAdvHalf::pushAndPullWeights  MPI_Waitany failed"
                << std::endl;
      exit(1);
    }
    if (idx == 0 || idx == 1) {
      // send finished
    		if(idx==0){

    		}else{

    		}
    } else if (idx == 2) { // got weights from left

    } else { // got weights from right side

    }
    ackedNum++;
  }
  setupCommBeforeIRecv(); // added 2019-09-25, after this call, neighborRank, r1Tag
  MPI_Irecv(recvBuf1, elemNum, dType, neighborRank, r1Tag, r1Comm, r1Request);

  //MPI_Barrier(MPI_COMM_WORLD);
}

/**
 * This is the consumer of the weights
 * comm thread
 */
void SyncP2PAdvHalf::commThdBody() {
  printf("[SYNCP2PADVHALFRAND] commThdBody \n");
   setupCommBeforeIRecv(); // added 2019-08-12, after this call, neighborRank, r1Tag;  are all properly setup
  // register one Irecv first
  MPI_Irecv(recvBuf1, elemNum, dType, neighborRank, r1Tag, r1Comm, r1Request);

  while (true) {
    // step 1, try push weights out
    pthread_mutex_lock(&pushMtx);
    while (pushCnt == 0) {
      pthread_cond_wait(&pushCV, &pushMtx);
    }
    // std::cout<<"rank"<<rank<<" comm thd is about to  push
    // weights"<<std::endl;
    this->_pushWeights();
    // std::cout<<"rank"<<rank<<" comm thd finished pushing weights"<<std::endl;

    pushCnt--;
    pthread_cond_signal(&pushCV);
    pthread_mutex_unlock(&pushMtx);

    // step 2
    // at this point, the two recieve buffers already contain the pulled Weights
    // because in _pushWeights, it actually do waitany on all Isends and Irecvs
    pthread_mutex_lock(&pullMtx);
    while (pullCnt == 1) {
      pthread_cond_wait(&pullCV, &pullMtx);
    }
    pullCnt++;
    pthread_cond_signal(&pullCV);
    pthread_mutex_unlock(&pullMtx);
  }
}

void *SyncP2PAdvHalf::staticCommThdHelper(void *voidArgs) {
  push_thd_args *pta = (push_thd_args *)voidArgs;
  SyncP2PAdvHalf *instance = pta->instance;
  int did = pta->deviceID;
  CudaUtils::setDevice(did);
  instance->commThdBody();
  delete pta;
  pthread_exit(NULL);
}

void SyncP2PAdvHalf::startCommThd() {
	int did;
		CudaUtils::mycudaGetDevice(&did);
  push_thd_args *pta = new push_thd_args(this, did);

  int pcerr = pthread_create(&commTid, NULL, &(SyncP2PAdvHalf::staticCommThdHelper),
                             (void *)pta);
  if (!pcerr) {
    // successfully create the thread
  } else {
    std::cerr << "failed to create push updates thd" << std::endl;
    exit(1);
  }
}

/**
 * Main thread calls pushWeight
 */
void SyncP2PAdvHalf::pushWeights(float *weights) {

  pthread_mutex_lock(&pushMtx);
  while (pushCnt == 1) {
    pthread_cond_wait(&pushCV, &pushMtx);
  }

  CudaUtils::memcpyDevice2Host(wBuf, weights, elemSz);

  pushCnt++;
  pthread_cond_signal(&pushCV);
  pthread_mutex_unlock(&pushMtx);
}

void SyncP2PAdvHalf::pullWeights(float *weights) {
  pthread_mutex_lock(&pullMtx);
  while (pullCnt ==
         0) { // pullCnt=0 means the pull thread has produced 0 weights
    pthread_cond_wait(&pullCV, &pullMtx);
  }
  CudaUtils::memcpyDevice2Host(wBuf, weights, elemSz);

#ifndef __APPLE__
#pragma omp parallel for
#endif
  for (int i = 0; i < elemNum; ++i) {
    wBuf[i] += (recvBuf1[i]); // 2019-09-25, weiz, only add one buffer one-sided neighbor
  }
  CudaUtils::memcpyHost2Device(weights, wBuf, elemSz);
  pullCnt--;
  pthread_cond_signal(&pullCV);
  pthread_mutex_unlock(&pullMtx);
}

/**
 * pick the
 */
void SyncP2PAdvHalf::pickNeighbours(int selfRank, int worldSize, int *neighborPtr){
	if(iters%2==0){
		if(selfRank%2==0){
			*neighborPtr = rightNeighborRank;
		}else{
			*neighborPtr = leftNeighborRank;
		}
	}else{
		if(selfRank%2==0){
			*neighborPtr = leftNeighborRank;
		}else{
			*neighborPtr = rightNeighborRank;
		}
	}
	iters++;
}

void SyncP2PAdvHalf::setupCommBeforeIRecv(){
	pickNeighbours(rank,  worldSize, &(neighborRank));
	r1Tag = neighborRank;

}

SyncP2PAdvHalf::~SyncP2PAdvHalf() {
  delete[] wBuf;
  delete[] sendBuf1;
  delete[] recvBuf1;

}

} /* namespace dlcomm */
