/*
 * SyncP2PAdvHalfRand.cpp
 *
 *  Created on: Sept 25, 2019
 *      Author: weiz
 *      Only a pair of learners talk to each other, it is almost like wildfire! except learners proceed in a lock-step.
 *      a good simulator for wildfire! convergence
 */

#include <iostream>
#include <string.h>

#include "../cuda/CudaUtils.h"
#include "SyncP2PAdvHalfRand.h"
namespace dlcomm {

SyncP2PAdvHalfRand::SyncP2PAdvHalfRand(int _rank, int _worldSize, int _elemNum)
    : rank(_rank), worldSize(_worldSize), elemNum(_elemNum) {
	neighborRank = (rank % 2 ==0)?(_rank+1):(_rank-1); // always assume N learners, where N%2==0 and N>=2 for syncp2padv
  // allocate memory
  elemSz = _elemNum * sizeof(float);
  this->sendBuf1 = new float[_elemNum];
  this->recvBuf1 = new float[_elemNum];
  this->wBuf = new float[_elemNum];
  /* added 2019-08-12, everyone uses the same seed and gets the same random sequence*/
  srand48_r(0, &(randBuffer));
  this->randpermArr = new int[_worldSize];
  for(int i =0 ; i < _worldSize; ++i){
	  randpermArr[i] = i;
  }
  /* end of added 2019-08-12 ***/
  initMPIRelated();
  initPthreadRelated();
  startCommThd();
}

// we will need a better communicator scheme
void SyncP2PAdvHalfRand::initMPIRelated() {
  // array_of_requests = new MPI_Request[4];
  s1Request = &array_of_requests[0];
  r1Request = &array_of_requests[1];
  dType = MPI_FLOAT;
  s1Comm = MPI_COMM_WORLD;
  s1Tag = rank;
  r1Comm = MPI_COMM_WORLD;
  r1Tag = neighborRank;
}

void SyncP2PAdvHalfRand::initPthreadRelated() {
  pthread_mutex_init(&(pushMtx), NULL);
  pthread_cond_init(&(pushCV), NULL);
  pthread_mutex_init(&(pullMtx), NULL);
  pthread_cond_init(&(pullCV), NULL);
  pushCnt = 0;
  pullCnt = 0;
}

/* push updates thread */

struct push_thd_args {
  SyncP2PAdvHalfRand *instance;
  int deviceID;
  push_thd_args(SyncP2PAdvHalfRand *_instance, int did) : instance(_instance), deviceID(did) {}
  ~push_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

void SyncP2PAdvHalfRand::_pushWeights() {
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
      std::cerr << "SyncP2PAdvHalfRand::pushAndPullWeights  MPI_Waitany failed"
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
void SyncP2PAdvHalfRand::commThdBody() {
  printf("[SYNCP2PADVRAND] commThdBody \n");
   setupCommBeforeIRecv(); // added 2019-08-12, after this call, leftRank, r1Tag; rightRank, r2Tag are all properly setup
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

void *SyncP2PAdvHalfRand::staticCommThdHelper(void *voidArgs) {
  push_thd_args *pta = (push_thd_args *)voidArgs;
  SyncP2PAdvHalfRand *instance = pta->instance;
  int did = pta->deviceID;
  CudaUtils::setDevice(did);
  instance->commThdBody();
  delete pta;
  pthread_exit(NULL);
}

void SyncP2PAdvHalfRand::startCommThd() {
	int did;
		CudaUtils::mycudaGetDevice(&did);
  push_thd_args *pta = new push_thd_args(this, did);

  int pcerr = pthread_create(&commTid, NULL, &(SyncP2PAdvHalfRand::staticCommThdHelper),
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
void SyncP2PAdvHalfRand::pushWeights(float *weights) {

  pthread_mutex_lock(&pushMtx);
  while (pushCnt == 1) {
    pthread_cond_wait(&pushCV, &pushMtx);
  }

  CudaUtils::memcpyDevice2Host(wBuf, weights, elemSz);

  pushCnt++;
  pthread_cond_signal(&pushCV);
  pthread_mutex_unlock(&pushMtx);
}

void SyncP2PAdvHalfRand::pullWeights(float *weights) {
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

/**
 * pick the
 */
void SyncP2PAdvHalfRand::pickNeighbours(int selfRank, int worldSize, int *neighborPtr){
	// step 1 generate the random permutation, by using Fisher–Yates shuffle Algorithm
	for(int i = worldSize -1; i > 0; i--){
		drand48_r(&randBuffer, &randValue);
		int randValueScaled = randValue*(i+1); // randValueScaled is between 0 to i
		int idxToSwap = randValueScaled;
		int temp = randpermArr[i]; // swap randpermArr[i] with randpermArr[idxToSwap]
		randpermArr[i] = randpermArr[idxToSwap];
		randpermArr[idxToSwap] = temp;
	}


	// step 2 find my left neighbor and right neighbor
	for(int i =0; i < worldSize; ++i){
		if(randpermArr[i] == selfRank){
			if(i%2==0){
				*neighborPtr = randpermArr[(i+1)%worldSize];
			}else{
				*neighborPtr = randpermArr[(i+worldSize - 1)%worldSize];
			}
			break;
		}
	}

}

void SyncP2PAdvHalfRand::setupCommBeforeIRecv(){
	pickNeighbours(rank,  worldSize, &(neighborRank));
	r1Tag = neighborRank;

}

SyncP2PAdvHalfRand::~SyncP2PAdvHalfRand() {
  delete[] wBuf;
  delete[] sendBuf1;
  delete[] sendBuf2;
  delete[] recvBuf1;
  delete[] recvBuf2;
  delete[] randpermArr;
}

} /* namespace dlcomm */
