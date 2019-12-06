/*
 * SyncP2P.cpp
 *
 *  Created on: Jun 14, 2017
 *      Author: weiz
 */

#include "SyncP2P.h"
#include <iostream>
#include <mpi.h>
#include <chrono>
#include "../cuda/CudaUtils.h"


namespace dlcomm {

SyncP2P::SyncP2P(int _rank, int _worldSize, int _elemNum)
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
#ifdef WEIZ_PROFILING
  d2hTimer = new Timer(std::string("d2h"), rank);
  sndTimer = new Timer(std::string("snd"), rank);
  sumTimer = new Timer(std::string("sum"), rank);
  h2dTimer = new Timer (std::string("h2d"), rank);
  irecvTimer = new Timer(std::string("irecv"), rank);
#endif

  initMPIRelated();
}

// we will need a better communicator scheme
void SyncP2P::initMPIRelated() {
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

  MPI_Irecv(recvBuf1, elemNum, dType, leftRank, r1Tag, r1Comm, r1Request);
  MPI_Irecv(recvBuf2, elemNum, dType, rightRank, r2Tag, r2Comm, r2Request);
}

SyncP2P::~SyncP2P() {
  delete[] wBuf;
  delete[] sendBuf1;
  delete[] sendBuf2;
  delete[] recvBuf1;
  delete[] recvBuf2;
}

void SyncP2P::pushAndPullWeights(float *weights) {
#ifdef WEIZ_PROFILING
  d2hTimer->tic();
#endif
  CudaUtils::memcpyDevice2Host(wBuf, weights, elemSz);
  CudaUtils::memcpyDevice2Host(sendBuf1, weights, elemSz);
  CudaUtils::memcpyDevice2Host(sendBuf2, weights, elemSz);

#ifdef WEIZ_PROFILING
   d2hTimer->toc();
#endif


#ifdef WEIZ_PROFILING
  sndTimer->tic();
#endif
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
    } else {               // got weights from right side
    }
    ackedNum++;
  }
#ifdef WEIZ_PROFILING
  sndTimer->toc();
#endif

#ifdef WEIZ_PROFILING
  	  sumTimer->tic();
#endif
#ifndef __APPLE__
#pragma omp parallel for
#endif
  for (int i = 0; i < elemNum; ++i) {
    wBuf[i] += recvBuf1[i] + recvBuf2[i];
  }
#ifdef WEIZ_PROFILING
  	  sumTimer->toc();
#endif

#ifdef WEIZ_PROFILING
  	  h2dTimer->tic();
#endif
  CudaUtils::memcpyHost2Device(weights, wBuf, elemSz);
#ifdef WEIZ_PROFILING
  	  h2dTimer->toc();
#endif

#ifdef WEIZ_PROFILING
  	  irecvTimer->tic();
#endif
  MPI_Irecv(recvBuf1, elemNum, dType, leftRank, r1Tag, r1Comm, r1Request);
  MPI_Irecv(recvBuf2, elemNum, dType, rightRank, r2Tag, r2Comm, r2Request);
#ifdef WEIZ_PROFILING
  	 irecvTimer->toc();
#endif
  //MPI_Barrier(MPI_COMM_WORLD);
}
} /* namespace dlcomm */
