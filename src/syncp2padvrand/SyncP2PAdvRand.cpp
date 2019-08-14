/*
 * SyncP2PAdvRand.cpp
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#include "SyncP2PAdvRand.h"

#include <iostream>
#include <string.h>

#include "../cuda/CudaUtils.h"
namespace dlcomm {

SyncP2PAdvRand::SyncP2PAdvRand(int _rank, int _worldSize, int _elemNum)
    : SyncP2PAdv(_rank, _worldSize, _elemNum), rank(_rank), worldSize(_worldSize), elemNum(_elemNum) {
  leftRank = (_rank + _worldSize - 1) % _worldSize;
  rightRank = (_rank + 1) % _worldSize;
  // allocate memory
  elemSz = _elemNum * sizeof(float);
  this->sendBuf1 = new float[_elemNum];
  this->sendBuf2 = new float[_elemNum];
  this->recvBuf1 = new float[_elemNum];
  this->recvBuf2 = new float[_elemNum];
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
void SyncP2PAdvRand::initMPIRelated() {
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

void SyncP2PAdvRand::initPthreadRelated() {
  pthread_mutex_init(&(pushMtx), NULL);
  pthread_cond_init(&(pushCV), NULL);
  pthread_mutex_init(&(pullMtx), NULL);
  pthread_cond_init(&(pullCV), NULL);
  pushCnt = 0;
  pullCnt = 0;
}

/* push updates thread */

struct push_thd_args {
  SyncP2PAdvRand *instance;
  push_thd_args(SyncP2PAdvRand *_instance) : instance(_instance) {}
  ~push_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

void SyncP2PAdvRand::_pushWeights() {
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
    		if(idx==0){
    			printf("r%d sent left r%d\n", rank, leftRank);
    		}else{
    			printf("r%d sent right r%d\n", rank, rightRank);
    		}
    } else if (idx == 2) { // got weights from left
    		printf("r%d recv from left r%d \n", rank, leftRank);
    } else { // got weights from right side
    		printf("r%d recv from right r%d\n", rank, rightRank);
    }
    ackedNum++;
  }
  setupCommBeforeIRecv(); // added 2019-08-12, after this call, leftRank, r1Tag; rightRank, r2Tag are all properly setup
  MPI_Irecv(recvBuf1, elemNum, dType, leftRank, r1Tag, r1Comm, r1Request);
  MPI_Irecv(recvBuf2, elemNum, dType, rightRank, r2Tag, r2Comm, r2Request);
  //MPI_Barrier(MPI_COMM_WORLD);
}

/**
 * This is the consumer of the weights
 * comm thread
 */
void SyncP2PAdvRand::commThdBody() {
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

void *SyncP2PAdvRand::staticCommThdHelper(void *voidArgs) {
  push_thd_args *pta = (push_thd_args *)voidArgs;
  SyncP2PAdvRand *instance = pta->instance;
  instance->commThdBody();
  delete pta;
  pthread_exit(NULL);
}

void SyncP2PAdvRand::startCommThd() {
  push_thd_args *pta = new push_thd_args(this);
  int pcerr = pthread_create(&commTid, NULL, &(SyncP2PAdvRand::staticCommThdHelper),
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
void SyncP2PAdvRand::pushWeights(float *weights) {

  pthread_mutex_lock(&pushMtx);
  while (pushCnt == 1) {
    pthread_cond_wait(&pushCV, &pushMtx);
  }

  CudaUtils::memcpyDevice2Host(wBuf, weights, elemSz);

  pushCnt++;
  pthread_cond_signal(&pushCV);
  pthread_mutex_unlock(&pushMtx);
}

void SyncP2PAdvRand::pullWeights(float *weights) {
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
void SyncP2PAdvRand::pickNeighbours(int selfRank, int worldSize, int *leftPtr, int *rightPtr){
	// step 1 generate the random permutation, by using Fisher–Yates shuffle Algorithm
	for(int i = worldSize -1; i > 0; i--){
		drand48_r(&randBuffer, &randValue);
		int randValueScaled = randValue*(i+1); // randValueScaled is between 0 to i
		int idxToSwap = randValueScaled;
		if(rank == 0){
			printf("idxToSwap %d \n", idxToSwap);
		}
		int temp = randpermArr[i]; // swap randpermArr[i] with randpermArr[idxToSwap]
		randpermArr[i] = randpermArr[idxToSwap];
		randpermArr[idxToSwap] = temp;
	}
	if(1){
		printf("randperm: ");
		for(int i = 0; i < worldSize; ++i){
			printf("%d ", randpermArr[i]);
		}
		printf("\n");
	}

	// step 2 find my left neighbor and right neighbor
	for(int i =0; i < worldSize; ++i){
		if(randpermArr[i] == selfRank){
			*leftPtr = randpermArr[(i+worldSize - 1)%worldSize];
			*rightPtr = randpermArr[(i+1)%worldSize];
			break;
		}
	}
	printf("r%d left:%d right %d\n", rank, leftRank, rightRank);
}

void SyncP2PAdvRand::setupCommBeforeIRecv(){
	pickNeighbours(rank,  worldSize, &(leftRank), &(rightRank));
	leftRank = (rank + worldSize - 1) % worldSize;
	  rightRank = (rank + 1) % worldSize;
	r1Tag = leftRank;
	r2Tag = rightRank;
	//r1Tag = MPI_ANY_TAG;
	//r2Tag = MPI_ANY_TAG;
}

SyncP2PAdvRand::~SyncP2PAdvRand() {
  delete[] wBuf;
  delete[] sendBuf1;
  delete[] sendBuf2;
  delete[] recvBuf1;
  delete[] recvBuf2;
  delete[] randpermArr;
}

} /* namespace dlcomm */
