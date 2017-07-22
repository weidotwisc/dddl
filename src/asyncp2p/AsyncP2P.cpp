/*
 * AsyncP2P.cpp
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#include "AsyncP2P.h"
#include <iostream>
#include <string.h>

#include "../cuda/CudaUtils.h"
namespace dlcomm {

AsyncP2P::AsyncP2P(int _rank, int _worldSize, int _elemNum)
    : rank(_rank), worldSize(_worldSize), elemNum(_elemNum) {
  leftRank = (_rank + _worldSize - 1) % _worldSize;
  rightRank = (_rank + 1) % _worldSize;
  sender = ((rank % 2 == 1) ? true : false);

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

void AsyncP2P::initWBuf(float *weightsOnDevice) {
  CudaUtils::memcpyDevice2Host(wBuf, weightsOnDevice, elemSz);
}

void AsyncP2P::initMPIRelated() {
  r1Request = &array_of_requests[0];
  r2Request = &array_of_requests[1];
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

void AsyncP2P::initPthreadRelated() {
  pthread_mutex_init(&wBufMtx, NULL);
  pthread_mutex_init(&(pushMtx), NULL);
  pthread_cond_init(&(pushCV), NULL);
  pushCnt = 0;
}

/* recieve threads */
struct comm_thd_args {
  AsyncP2P *instance;
  comm_thd_args(AsyncP2P *_instance) : instance(_instance) {}
  ~comm_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

void AsyncP2P::avgWeights(float *w) {
  pthread_mutex_lock(&wBufMtx);
#ifndef __APPLE__
#pragma omp parallel for
#endif
  for (int i = 0; i < elemNum; ++i) {
    wBuf[i] = (w[i] + wBuf[i]) / 2;
  }
  pthread_mutex_unlock(&wBufMtx);
}

void AsyncP2P::recieverThdBody() {
  // register two Irecvs first
  // FIXME: Xiangru lock should protect from seeing weights to weights averaged
  // all the time.
  MPI_Irecv(recvBuf1, elemNum, dType, leftRank, r1Tag, r1Comm, r1Request);
  MPI_Irecv(recvBuf2, elemNum, dType, rightRank, r2Tag, r2Comm, r2Request);
  int idx;
  MPI_Status status;
  int toAckNum = 2;
  while (true) {
    int err = MPI_Waitany(toAckNum, array_of_requests, &idx, &status);
    int srcRank = status.MPI_SOURCE;
    int recvTag = status.MPI_TAG;
    MPI_Comm recvComm = (idx == 0) ? r1Comm : r2Comm;
    float *recvBuf = (idx == 0) ? recvBuf1 : recvBuf2;
    float *sendBuf = (idx == 0) ? sendBuf1 : sendBuf2;
    int sTag = (idx == 0) ? s1Tag : s2Tag;
    MPI_Comm sComm = (idx == 0) ? s1Comm : s2Comm;
    pthread_mutex_lock(&wBufMtx);
    memcpy(sendBuf, wBuf, elemSz);
    pthread_mutex_unlock(&wBufMtx);
    avgWeights(recvBuf);
    MPI_Irecv(recvBuf, elemNum, dType, srcRank, recvTag, recvComm,
              &array_of_requests[idx]);
    MPI_Send(sendBuf, elemNum, dType, srcRank, sTag, sComm);
  }
}

void AsyncP2P::_send(int idx) {
  // step 1 send to my neighbour
  float *buf;
  int dest, tag;
  MPI_Comm comm;
  if (idx == 0) {
    buf = sendBuf1;
    dest = leftRank;
    tag = s1Tag;
    comm = s1Comm;
  } else {
    buf = sendBuf2;
    dest = rightRank;
    tag = s2Tag;
    comm = s2Comm;
  }

  MPI_Send(buf, elemNum, dType, dest, tag, comm);

  // step 2 recieve from my neighbour
  int source;
  MPI_Status status;
  if (idx == 0) {
    buf = recvBuf1;
    source = leftRank;
    tag = r1Tag;
    comm = r1Comm;
  } else {
    buf = recvBuf2;
    source = rightRank;
    tag = r2Tag;
    comm = r2Comm;
  }
  MPI_Recv(buf, elemNum, dType, source, tag, comm, &status);

  // step 3 average weights
  avgWeights(buf);
}

void AsyncP2P::senderThdBody() {
  int targetIdx = 0;
  while (true) {
    pthread_mutex_lock(&pushMtx);
    while (pushCnt == 0) {
      pthread_cond_wait(&pushCV, &pushMtx);
    }

    float *buf = (targetIdx == 0) ? sendBuf1 : sendBuf2;
    pthread_mutex_lock(&wBufMtx);
    memcpy(buf, wBuf, elemSz);
    // FIXME: Xiangru: unlock until weights averaged with receiver's response
    pthread_mutex_unlock(&wBufMtx);
    pushCnt--;
    pthread_cond_signal(&pushCV);
    pthread_mutex_unlock(&pushMtx);
    _send(targetIdx);
    targetIdx = (targetIdx + 1) % 2;
  }
}

void AsyncP2P::commThdBody() {
  if (sender) {
    senderThdBody();
  } else {
    recieverThdBody();
  }
}

void *AsyncP2P::staticCommThdHelper(void *voidArgs) {
  comm_thd_args *pta = (comm_thd_args *)voidArgs;
  AsyncP2P *instance = pta->instance;
  instance->commThdBody();
  delete pta;
  pthread_exit(NULL);
}

void AsyncP2P::startCommThd() {
  comm_thd_args *cta = new comm_thd_args(this);
  int pcerr = pthread_create(&commTid, NULL, &(AsyncP2P::staticCommThdHelper),
                             (void *)cta);
  if (!pcerr) {
    // successfully create the thread
  } else {
    std::cerr << "failed to create push updates thd" << std::endl;
    exit(1);
  }
}

/*main thread*/
void AsyncP2P::pushWeights(float *weights) {
  // regardless reciever or sender, al
  pthread_mutex_lock(&wBufMtx);
  CudaUtils::memcpyDevice2Host(wBuf, weights, elemSz);
  pthread_mutex_unlock(&wBufMtx);
  if (sender) {
    pthread_mutex_lock(&pushMtx);
    while (pushCnt == 1) {
      pthread_cond_wait(&pushCV, &pushMtx);
    }
    pushCnt++;
    pthread_cond_signal(&pushCV);
    pthread_mutex_unlock(&pushMtx);
  } else {
    // if it is a reciever, do nothing
  }
}

void AsyncP2P::pullWeights(float *weights) {
  // FIXME: w should be locked while applying gradient, the lock should be
  // applied when cpu sees the weights with gradient applied.
  pthread_mutex_lock(&wBufMtx);
  CudaUtils::memcpyHost2Device(weights, wBuf, elemSz);
  pthread_mutex_unlock(&wBufMtx);
}

AsyncP2P::~AsyncP2P() {
  delete[] wBuf;
  delete[] sendBuf1;
  delete[] sendBuf2;
  delete[] recvBuf1;
  delete[] recvBuf2;
}

} /* namespace dlcomm */
