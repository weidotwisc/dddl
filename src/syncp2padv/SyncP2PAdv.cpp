/*
 * SyncP2PAdv.cpp
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#include "SyncP2PAdv.h"
#include <iostream>
#include <string.h>

#include "../cuda/CudaUtils.h"
namespace dlcomm {

SyncP2PAdv::SyncP2PAdv(int _rank, int _worldSize, int _elemNum)
    : rank(_rank), worldSize(_worldSize), elemNum(_elemNum) {
  leftRank = (_rank + _worldSize - 1) % _worldSize;
  rightRank = (_rank + 1) % _worldSize;
  // allocate memory
  elemSz = _elemNum * sizeof(float);
  this->sendBuf1 = new float[_elemNum];
  this->sendBuf2 = new float[_elemNum];
  this->recvBuf1 = new float[_elemNum];
  this->recvBuf2 = new float[_elemNum];
  this->wBuf = new float[_elemNum];

  initMPIRelated();
  initPthreadRelated();
  startCommThd();
}

// we will need a better communicator scheme
void SyncP2PAdv::initMPIRelated() {
  // array_of_requests = new MPI_Request[4];
  s1Request = &array_of_requests[0];
  s2Request = &array_of_requests[1];
  r1Request = &array_of_requests[2];
  r2Request = &array_of_requests[3];
  dType = MPI_FLOAT;
  s1Comm = MPI_COMM_WORLD;
  s1Tag = rank;
  s2Comm = MPI_COMM_WORLD;
  s2Tag = rank;
  r1Comm = MPI_COMM_WORLD;
  r1Tag = leftRank;
  r2Comm = MPI_COMM_WORLD;
  r2Tag = rightRank;
}

void SyncP2PAdv::initPthreadRelated() {
  pthread_mutex_init(&(pushMtx), NULL);
  pthread_cond_init(&(pushCV), NULL);
  pthread_mutex_init(&(pullMtx), NULL);
  pthread_cond_init(&(pullCV), NULL);
  pushCnt = 0;
  pullCnt = 0;
}

/* push updates thread */

struct push_thd_args {
  SyncP2PAdv *instance;
int deviceID;
  push_thd_args(SyncP2PAdv *_instance, int did) : instance(_instance), deviceID(did) {}
  ~push_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

void SyncP2PAdv::_pushWeights() {
  memcpy(sendBuf1, wBuf, elemSz);

  memcpy(sendBuf2, wBuf, elemSz);

  // send to the left rank
  MPI_Isend(sendBuf1, elemNum, dType, leftRank, s1Tag, s1Comm, s1Request);

  // send to the right rank
  MPI_Isend(sendBuf2, elemNum, dType, rightRank, s2Tag, s2Comm, s2Request);

  int ackedNum = 0;
  int toAckNum = 4;
  while (ackedNum != toAckNum) {
    int idx;
    MPI_Status status;

    int err = MPI_Waitany(toAckNum, array_of_requests, &idx, &status);

    if (err != MPI_SUCCESS) {
      std::cerr << "SyncP2P::pushAndPullWeights  MPI_Waitany failed"
                << std::endl;
      exit(1);
    }
    if (idx == 0 || idx == 1) {
      // send finished
    } else if (idx == 2) { // got weights from left

    } else { // got weights from right side
    }
    ackedNum++;
  }

  MPI_Irecv(recvBuf1, elemNum, dType, leftRank, r1Tag, r1Comm, r1Request);
  MPI_Irecv(recvBuf2, elemNum, dType, rightRank, r2Tag, r2Comm, r2Request);
  //MPI_Barrier(MPI_COMM_WORLD);
}

/**
 * This is the consumer of the weights
 * comm thread
 */
void SyncP2PAdv::commThdBody() {
  printf("[SYNCP2PADV] commThdBody \n");
  // register two Irecvs first
  MPI_Irecv(recvBuf1, elemNum, dType, leftRank, r1Tag, r1Comm, r1Request);
  MPI_Irecv(recvBuf2, elemNum, dType, rightRank, r2Tag, r2Comm, r2Request);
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

void *SyncP2PAdv::staticCommThdHelper(void *voidArgs) {
  push_thd_args *pta = (push_thd_args *)voidArgs;
  SyncP2PAdv *instance = pta->instance;
  int did = pta->deviceID;
  CudaUtils::setDevice(did);
  instance->commThdBody();
  delete pta;
  pthread_exit(NULL);
}

void SyncP2PAdv::startCommThd() {
	int did;
		CudaUtils::mycudaGetDevice(&did);
  push_thd_args *pta = new push_thd_args(this, did);
  int pcerr = pthread_create(&commTid, NULL, &(SyncP2PAdv::staticCommThdHelper),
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
void SyncP2PAdv::pushWeights(float *weights) {

  pthread_mutex_lock(&pushMtx);
  while (pushCnt == 1) {
    pthread_cond_wait(&pushCV, &pushMtx);
  }

  CudaUtils::memcpyDevice2Host(wBuf, weights, elemSz);

  pushCnt++;
  pthread_cond_signal(&pushCV);
  pthread_mutex_unlock(&pushMtx);
}

void SyncP2PAdv::pullWeights(float *weights) {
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
    wBuf[i] += (recvBuf1[i] + recvBuf2[i]);
  }
  CudaUtils::memcpyHost2Device(weights, wBuf, elemSz);
  pullCnt--;
  pthread_cond_signal(&pullCV);
  pthread_mutex_unlock(&pullMtx);
}

SyncP2PAdv::~SyncP2PAdv() {
  delete[] wBuf;
  delete[] sendBuf1;
  delete[] sendBuf2;
  delete[] recvBuf1;
  delete[] recvBuf2;
}

} /* namespace dlcomm */
