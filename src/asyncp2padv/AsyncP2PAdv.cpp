/*
 * AsyncP2PAdv.cpp
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#include "AsyncP2PAdv.h"
#include "utils/OPTIM.h"
#include "utils/MathUtils.h"
#include <iostream>
#include <unistd.h>
#include <string.h>

#include "../cuda/CudaUtils.h"
namespace dlcomm {

AsyncP2PAdv::AsyncP2PAdv(int _rank, int _worldSize, int _elemNum)
    : rank(_rank), worldSize(_worldSize), elemNum(_elemNum) , epoch(1), miniBatch(0){
  leftRank = (_rank + _worldSize - 1) % _worldSize;
  rightRank = (_rank + 1) % _worldSize;
  sender = ((rank % 2 == 1) ? true : false); // odd
  //rank is sender, even rank is reciever
  // nice property single learner also works! because it is a reciever and dont
  // have to send any weights out

  // allocate memory
  elemSz = _elemNum * sizeof(float);
  this->sendBuf1 = new float[_elemNum];
  this->sendBuf2 = new float[_elemNum];
  this->recvBuf1 = new float[_elemNum];
  this->recvBuf2 = new float[_elemNum];
  this->w = new float[_elemNum]; // the weights copy main thd
  this->g = new float[_elemNum]; // the accumulated gradients, need be reset as 0
  this->gBuf = new float[_elemNum]; // host buffer to copy g from gpu
  this->gPrime = new float[_elemNum]; // a copy of gradients to call optim.sgd
  this->wPrime = new float[_elemNum]; // a copy of weights to call optim.sgd

  initMPIRelated();
  initPthreadRelated();
  startCommThd();

  if(rank == logisticsMasterRank){
	  startLogisticsThd();
  }

  gossipy = true;
}

void AsyncP2PAdv::initWBuf(float *weightsOnDevice) {
  CudaUtils::memcpyDevice2Host(w, weightsOnDevice, elemSz);
  CudaUtils::memcpyDevice2Host(wPrime, weightsOnDevice, elemSz); // at beginning, w'=w
}

void AsyncP2PAdv::initMPIRelated() {
	// step1 msgs between neighbors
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

  // step 2 logistics
  MPI_Comm_dup(MPI_COMM_WORLD, &logisticsComm);
  minibatchTag = 1;
  epochTag = 2;
  logisticsMasterRank = 0;
}

void AsyncP2PAdv::initPthreadRelated() {
	// in this protocol, we only need to protect atomitity w/o using conditional variables
	pthread_mutex_init(&pullWeightsMtx, NULL);
	pthread_mutex_init(&pushGradientsMtx, NULL);

}

/* recieve threads */
struct comm_thd_args {
  AsyncP2PAdv *instance;
  comm_thd_args(AsyncP2PAdv *_instance) : instance(_instance) {}
  ~comm_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

/**
 * w = (sendBuf+recvBuf)/2
 */
void AsyncP2PAdv::avgWeights(float *sendBuf, float *recvBuf) {

#ifndef __APPLE__
#pragma omp parallel for
#endif
  for (int i = 0; i < elemNum; ++i) {
    w[i] = (sendBuf[i] + recvBuf[i]) / 2;
  }

}

void AsyncP2PAdv::recieverThdBody() {
  // register two Irecvs first
  MPI_Irecv(recvBuf1, elemNum, dType, leftRank, r1Tag, r1Comm, r1Request);
  MPI_Irecv(recvBuf2, elemNum, dType, rightRank, r2Tag, r2Comm, r2Request);
  int idx;
  MPI_Status status;
  int toAckNum = 2;
  int flag=0;
  while (true) {
	int err=  MPI_Testany(toAckNum, array_of_requests, &idx, &flag, &status);
    if(flag){ // recieved something, avg weights
    	    // prepare mpi metadata
    		int srcRank = status.MPI_SOURCE;
    		int recvTag = status.MPI_TAG;
    		MPI_Comm recvComm = (idx == 0) ? r1Comm : r2Comm;
    		float *recvBuf = (idx == 0) ? recvBuf1 : recvBuf2;
    		float *sendBuf = (idx == 0) ? sendBuf1 : sendBuf2;
    		int sTag = (idx == 0) ? s1Tag : s2Tag;
    		MPI_Comm sComm = (idx == 0) ? s1Comm : s2Comm;

    		pthread_mutex_lock(&pullWeightsMtx);
    		memcpy(sendBuf, w, elemSz);
    		MPI_Send(sendBuf, elemNum, dType, srcRank, sTag, sComm);
    		avgWeights(sendBuf, recvBuf);
    		pthread_mutex_unlock(&pullWeightsMtx);
    		MPI_Irecv(recvBuf, elemNum, dType, srcRank, recvTag, recvComm,
    				&array_of_requests[idx]);
		flag = 0; // i dont think we really need this, but lets try
    }
     // check if there is any update
    	bool toCallApplyUpdateFlag = false;

    	// try updates, breaks into two atomic regions: region1 get gradients if any; region 2 apply weight updats
    	pthread_mutex_lock(&pushGradientsMtx);
    	if(newGradFlag){
    		memcpy(gPrime, g, elemSz);
    		//memset(g, 0, elemSz); // 2017-08-02 suggested by Xiangru, no need to set 0 as newGradFlag==false indicates we can overwrite it
    		toCallApplyUpdateFlag = true;
    		newGradFlag = false;
    	}
    	pthread_mutex_unlock(&pushGradientsMtx);
    	if(toCallApplyUpdateFlag){
    		OPTIM::sgd(wPrime, w, gPrime); // we assume that sgd takes much longer than just memcpy,
    		pthread_mutex_lock(&pullWeightsMtx);
    		memcpy(w, wPrime, elemSz);
    		pthread_mutex_unlock(&pullWeightsMtx);
    	}
    	usleep(1); // sleep 1 microsecond


  }
}

void AsyncP2PAdv::_senderSend(int idx) {
  // step 1 send to my neighbour
  float *sBuf;
  int dest, tag;
  MPI_Comm comm;
  if (idx == 0) {
    sBuf = sendBuf1;
    dest = leftRank;
    tag = s1Tag;
    comm = s1Comm;
  } else {
    sBuf = sendBuf2;
    dest = rightRank;
    tag = s2Tag;
    comm = s2Comm;
  }

  MPI_Send(sBuf, elemNum, dType, dest, tag, comm);

  // step 2 recieve from my neighbour
  float *rBuf;
  int source;
  MPI_Status status;
  if (idx == 0) {
    rBuf = recvBuf1;
    source = leftRank;
    tag = r1Tag;
    comm = r1Comm;
  } else {
    rBuf = recvBuf2;
    source = rightRank;
    tag = r2Tag;
    comm = r2Comm;
  }
  MPI_Recv(rBuf, elemNum, dType, source, tag, comm, &status);

  // step 3 average weights
  pthread_mutex_lock(&pullWeightsMtx);
  avgWeights(sBuf, rBuf);
  pthread_mutex_unlock(&pullWeightsMtx);
}

void AsyncP2PAdv::senderThdBody() {
  int targetIdx = 0;
  while (true) {
	  // step 1, send, recieve and average
	bool toCallApplyUpdateFlag = false;
	if(newGradFlag){
		pthread_mutex_lock(&pushGradientsMtx); // note: TODO, i actually need a fence here for double locking
		if(newGradFlag){
			memcpy(gPrime,g, elemSz);
			//memset(g,0, elemSz); // 2017-08-01 suggested by Xiangru, dont need to set 0 here, b/c newGradFlag is false shortly
			newGradFlag = false;
			toCallApplyUpdateFlag = true;
		}
		pthread_mutex_unlock(&pushGradientsMtx);
	}
	if(toCallApplyUpdateFlag){
		OPTIM::sgd(wPrime, w, gPrime);
	}
	if(gossipy || toCallApplyUpdateFlag){ // send weights
	  std::cout<<"toCAllApplyUpdateFlag"<<toCallApplyUpdateFlag<<std::endl;
		float *buf = (targetIdx == 0) ? sendBuf1 : sendBuf2;
		if(toCallApplyUpdateFlag){ // use updated weights
			memcpy(buf, wPrime, elemSz);
		}else{
			memcpy(buf, w, elemSz); // use averaged weights
		}
		_senderSend(targetIdx);
		targetIdx = (targetIdx + 1) % 2;
	}
	usleep(1); // sleep for 1 microsecond

  }
}

void AsyncP2PAdv::commThdBody() {
  if (sender) {
    senderThdBody();
  } else {
    recieverThdBody();
  }
}

void *AsyncP2PAdv::staticCommThdHelper(void *voidArgs) {
  comm_thd_args *pta = (comm_thd_args *)voidArgs;
  AsyncP2PAdv *instance = pta->instance;
  instance->commThdBody();
  delete pta;
  pthread_exit(NULL);
}

void AsyncP2PAdv::startCommThd() {
  comm_thd_args *cta = new comm_thd_args(this);
  int pcerr = pthread_create(&commTid, NULL, &(AsyncP2PAdv::staticCommThdHelper),
                             (void *)cta);
  if (!pcerr) {
    // successfully create the thread
  } else {
    std::cerr << "failed to create comm updates thd" << std::endl;
    exit(1);
  }
}


struct logistics_thd_args {
  AsyncP2PAdv *instance;
  logistics_thd_args(AsyncP2PAdv *_instance) : instance(_instance) {}
  ~logistics_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

void AsyncP2PAdv::logisticsThdBody(){
	  int totalMinibatch = 0;
	  int miniBatchBuf = 0;
	  MPI_Request minibatchRequest;
	  MPI_Irecv(&miniBatchBuf, 1, MPI_INT, MPI_ANY_SOURCE, minibatchTag, logisticsComm, &minibatchRequest);
	  MPI_Status minibatchStatus;

	  while (true) {
		int err=  MPI_Wait(&minibatchRequest, &minibatchStatus);
		int srcRank = minibatchStatus.MPI_SOURCE;
	    totalMinibatch += miniBatchBuf;
	    int _epoch = totalMinibatch / minibatchPerEpoch + 1; // epoch starts from 1
	    MPI_Send(&_epoch, 1, MPI_INT, srcRank, epochTag, logisticsComm);
	    MPI_Irecv(&miniBatchBuf, 1, MPI_INT, MPI_ANY_SOURCE, minibatchTag, logisticsComm, &minibatchRequest);
	  }

}

void *AsyncP2PAdv::staticLogisticsThdHelper(void *voidArgs){
	logistics_thd_args *lta = (logistics_thd_args *)voidArgs;
	  AsyncP2PAdv *instance = lta->instance;
	  instance->logisticsThdBody();
	  delete lta;
	  pthread_exit(NULL);
}

void AsyncP2PAdv::startLogisticsThd(){
	logistics_thd_args *lta = new logistics_thd_args(this);
	  int pcerr = pthread_create(&commTid, NULL, &(AsyncP2PAdv::staticLogisticsThdHelper),
	                             (void *)lta);
	  if (!pcerr) {
	    // successfully create the thread
	  } else {
	    std::cerr << "failed to create logistics thd" << std::endl;
	    exit(1);
	  }
}

/*main thread*/

void AsyncP2PAdv::senderMainThdPullWeights(float *weights){
	pthread_mutex_lock(&pullWeightsMtx);
	CudaUtils::memcpyHost2Device(weights, w, elemSz);
	pthread_mutex_unlock(&pullWeightsMtx);
}





void AsyncP2PAdv::senderMainThdPushGradients(float *grad){
	pthread_mutex_lock(&pushGradientsMtx);
	if(!newGradFlag){
		CudaUtils::memcpyDevice2Host(g, grad, elemSz);
		newGradFlag = true; // generate a new grad flag
	}else{
		CudaUtils::memcpyDevice2Host(gBuf, grad, elemSz);
		MathUtils::s_vec_add(g, gBuf, elemNum);
	}
	pthread_mutex_unlock(&pushGradientsMtx);

}

/**
 * atomically copy weights from gpu to cpu
 */
void AsyncP2PAdv::recieverMainThdPullWeights(float *weights){
	pthread_mutex_lock(&pullWeightsMtx);
	CudaUtils::memcpyHost2Device(weights, w, elemSz);
	pthread_mutex_unlock(&pullWeightsMtx);
}

/**
 * accmulate gradients
 */
void AsyncP2PAdv::recieverMainThdPushGradients(float *grad){
	pthread_mutex_lock(&pushGradientsMtx);
	if(!newGradFlag){
		CudaUtils::memcpyDevice2Host(g, grad, elemSz);
		newGradFlag = true;
	}else{
		CudaUtils::memcpyDevice2Host(gBuf, grad, elemSz);
		MathUtils::s_vec_add(g, gBuf, elemNum);
	}
	pthread_mutex_unlock(&pushGradientsMtx);


}


void AsyncP2PAdv::pullWeights(float *weights) {
	if(sender){
		senderMainThdPullWeights(weights);
	}else{
		recieverMainThdPullWeights(weights);
	}
}

void AsyncP2PAdv::pushGradients(float *gradients) {
	if(sender){
		senderMainThdPushGradients(gradients);
	}else{
		recieverMainThdPushGradients(gradients);
	}
	logMiniBatch(); // added on 2017-07-18
}

/* logistics logic*/
void AsyncP2PAdv::logMiniBatch(){
	miniBatch++;
	if(miniBatch%10==0){
		int msg =10;
		MPI_Send(&msg, 1, MPI_INT, logisticsMasterRank, minibatchTag, logisticsComm);
		int _epoch = 0;
		MPI_Status epochStatus;
		MPI_Recv(&_epoch, 1, MPI_INT, logisticsMasterRank, epochTag ,logisticsComm,  &epochStatus);
		epoch = _epoch;
	}
}

int AsyncP2PAdv::getEpoch(){
	return epoch;
}

void AsyncP2PAdv::setMinibatchPerEpoch(int mbpe){
	minibatchPerEpoch = mbpe;
}

/*end of logistics logic*/




/* end of main thread*/

AsyncP2PAdv::~AsyncP2PAdv() {
  delete[] w;
  delete[] wPrime;
  delete[] g;
  delete[] gBuf;
  delete[] gPrime;
  delete[] sendBuf1;
  delete[] sendBuf2;
  delete[] recvBuf1;
  delete[] recvBuf2;

}

} /* namespace dlcomm */
