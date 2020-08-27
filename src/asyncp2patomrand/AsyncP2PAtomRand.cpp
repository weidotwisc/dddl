/*
 * AsyncP2PAtomRand.cpp
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#include "AsyncP2PAtomRand.h"
#include <iostream>
#include <string.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <assert.h>
#include "../cuda/CudaUtils.h"
namespace dlcomm {

AsyncP2PAtomRand::AsyncP2PAtomRand(int _rank, int _worldSize, int _elemNum)
:  rank(_rank), worldSize(_worldSize), elemNum(_elemNum), outstanding(0),
      sendMsgCnt(0) , epoch(1),totalEpochs(1), miniBatch(0),senderExitFlag(false), recieverExitFlag(false), totalMBsRecieved(0) {

  sender = ((rank % 2 == 1) ? true : false); // odd  rank is sender, even rank is reciever
  /* 2019-07-31 weiz add logic for randomization*/
  //srand(time(NULL));
  //srand(_rank); // 2019-08-09, use rank as seed in as time(NULL) seems to return timeofday in secs ,not good for all learners
  srand48_r(0, &(randBuffer));
  initRecieverRankArr(_worldSize);
  /* 2019-07-31 weiz add logic for randomization*/
  logFreq = 1;
  // allocate memory
  elemSz = _elemNum * sizeof(float);
  this->sendBuf = new float[_elemNum];
  this->recvBuf = new float[_elemNum];
  CudaUtils::mycudaMallocHost(&(this->wBuf), elemSz);
  if(sender){
	  this->senderQueueBuf = new float[_elemNum];
  }
  initMPIRelated();
  initPthreadRelated();
  
}

void AsyncP2PAtomRand::initRecieverRankArr(int _worldSize){
	this->recieversNum = (int) ceil((float) _worldSize / (float) 2);
	this->recieverRankArr = new int[recieversNum];
	for(int i = 0; i < recieversNum; ++i){
		recieverRankArr[i] = i*2;
	}
}

int AsyncP2PAtomRand::pickAReciever(){
	//int idx = rand() % recieversNum;
	//int r = recieverRankArr[idx];
	drand48_r(&randBuffer, &randValue);
	int randValueScaled = randValue * (int) (worldSize/2); // randValued scaled is [0, worldsize/2-1]
	int dist = 1+randValueScaled*2; // dist is [1, 3,5,7,worldisze-1]
	int r = (rank + dist) % worldSize;
	//printf("%d picked %d \n", rank, r);
	//std::cout<<"r"<<rank<<" picked r"<<r<<std::endl;
	return r;
}

void AsyncP2PAtomRand::initWBuf(float *weightsOnDevice) {
  std::cout<<"[AsyncP2PAtomRand] initWbuf about to cpy device to host"<<std::endl;
  CudaUtils::memcpyDevice2Host(wBuf, weightsOnDevice, elemSz);
// modified on 2019-02-01 so that initWBuf is the call that will start the comm thds
  	std::cout<<"[AsyncP2PAtomRand] about to start comm thd"<<std::endl;
  	startCommThd(); // bug fix on 2018-01-29, makes sure that comm threads are started after the weights are properly initialized
  	std::cout<<"[AsyncP2PAtomRand] after start comm thd"<<std::endl;
  	if(rank == logisticsMasterRank){
  	  startLogisticsThd();
  	}
  	std::cout<<"[AsyncP2PAtomRand] after start logistics thd"<<std::endl;
}

void AsyncP2PAtomRand::initMPIRelated() {
	// step1 msgs between neighbors
  rRequest = &array_of_requests[0];

  dType = MPI_FLOAT;
  sComm = MPI_COMM_WORLD;
  sTag = ASYNCP2PATOMRAND_TAG;

  rComm = MPI_COMM_WORLD;
  rTag = ASYNCP2PATOMRAND_TAG;


  // step 2 logistics
  MPI_Comm_dup(MPI_COMM_WORLD, &logisticsComm);
  minibatchTag = 1;
  epochTag = 2;
  logisticsMasterRank = 0;
}

void AsyncP2PAtomRand::initPthreadRelated() {
	// step 1 msg sending/recieving from neighbors
  pthread_mutex_init(&recieverAtomMtx, NULL);
  pthread_mutex_init(&outstandingMtx, NULL);
  pthread_cond_init(&(outstandingCV), NULL);
  pthread_mutex_init(&(senderPCMtx), NULL);
  pthread_cond_init(&(senderPCEmpty), NULL);
  pthread_cond_init(&(senderPCFill), NULL);
	if(sender){
		pthread_mutex_init(&senderExitFlagMtx, NULL);
	}else{
		pthread_mutex_init(&recieverExitFlagMtx, NULL);
	}

}

/* recieve threads */
struct comm_thd_args {
  AsyncP2PAtomRand *instance;
  int deviceID;
  comm_thd_args(AsyncP2PAtomRand *_instance, int did) : instance(_instance), deviceID(did) {} //2019-02-01, setDeviceID in comm thread
  ~comm_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

/**
 * wBuf = (sendBuf+recvBuf)/2
 * sender doesn't need lock protection as atomicity is protected by "outstanding" (var) happen-before relationship
 * reciever's atomicity is protected via the caller(i.e. recieverThdBody)
 */
void AsyncP2PAtomRand::avgWeights(float * __restrict__ sendBuf, float * __restrict__ recvBuf) {

#ifndef __APPLE__
#pragma omp parallel for 
#endif
  for (int i = 0; i < elemNum; ++i) {
    wBuf[i] = (sendBuf[i] + recvBuf[i]) / 2;
  }

}

void AsyncP2PAtomRand::recieverThdBody() {

  MPI_Irecv(recvBuf, elemNum, dType, MPI_ANY_SOURCE, rTag, rComm, rRequest);

  int idx=0;
  MPI_Status status;
  int flag = 0;
  int toAckNum = 1; // weiz, fixed 2019-10-05, it was 2 before
  while (true) {

	  //int err = MPI_Waitany(toAckNum, array_of_requests, &idx, &status);
	  int err = MPI_Testany(toAckNum, array_of_requests, &idx, &flag, &status);
	  if(flag){
		  int srcRank = status.MPI_SOURCE;
		  int recvTag = status.MPI_TAG;

		  assert(idx==0);
		  pthread_mutex_lock(&recieverAtomMtx);
		  memcpy(sendBuf, wBuf, elemSz);
		  MPI_Send(sendBuf, elemNum, dType, srcRank, sTag, sComm);
		  avgWeights(sendBuf, recvBuf);
		  pthread_mutex_unlock(&recieverAtomMtx);
		  MPI_Irecv(recvBuf, elemNum, dType, MPI_ANY_SOURCE, rTag, rComm,
				  &array_of_requests[idx]);
		  flag = 0;
	  }
	  pthread_mutex_lock(&recieverExitFlagMtx);
	  if(recieverExitFlag){
		  pthread_mutex_unlock(&recieverExitFlagMtx);
		  return;
	  }
    		pthread_mutex_unlock(&recieverExitFlagMtx);
  }//while(true)

}

/* 2019-08-01, weiz, the major difference between asyncp2patom and asyncp2patomrand is passing recieverRank instead of idx, as we know idx always is zero, we just need
 * to know who we need to send it too.*/
void AsyncP2PAtomRand::_senderSend(int dstRank) {
  // step 1 send to my neighbour


  float *sBuf = sendBuf;
  MPI_Send(sBuf, elemNum, dType, dstRank, ASYNCP2PATOMRAND_TAG, sComm);

  // step 2 recieve from my neighbour
  float *rBuf = recvBuf;
  int source = dstRank;
  MPI_Status status;
  MPI_Recv(rBuf, elemNum, dType, source, ASYNCP2PATOMRAND_TAG, rComm, &status);

  // step 3 average weights
  avgWeights(sBuf, rBuf);
}

void AsyncP2PAtomRand::senderThdBody() {
  int targetIdx = 0;
  while (true) {
	  // step 1, send, recieve and average
	pthread_mutex_lock(&senderPCMtx);
    while (sendMsgCnt == 0) {
      pthread_cond_wait(&senderPCFill, &senderPCMtx);
    }

    float *buf = this->sendBuf;
    memcpy(buf, senderQueueBuf, elemSz);
    sendMsgCnt--;
    pthread_cond_signal(&senderPCEmpty);
    pthread_mutex_unlock(&senderPCMtx);
    int recieverRank = pickAReciever();
    //printf("recieverRank for r%d is r%d \n", rank, recieverRank);
    fflush(stdout); 
    _senderSend(recieverRank);


    // step2, notify main thread that the last round of send/recv/avg is done
    pthread_mutex_lock(&outstandingMtx);
    outstanding--;
    pthread_cond_signal(&outstandingCV);
    pthread_mutex_unlock(&outstandingMtx);

    pthread_mutex_lock(&senderExitFlagMtx);
    	if(senderExitFlag){
    		pthread_mutex_unlock(&senderExitFlagMtx);
    		//pthread_exit(NULL);
    		return;
    	}
    	pthread_mutex_unlock(&senderExitFlagMtx);
  }
}

void AsyncP2PAtomRand::commThdBody() {
  if (sender) {
    senderThdBody();
  } else {
    recieverThdBody();
  }
}

void *AsyncP2PAtomRand::staticCommThdHelper(void *voidArgs) {
  comm_thd_args *pta = (comm_thd_args *)voidArgs;
  AsyncP2PAtomRand *instance = pta->instance;
  int did = pta->deviceID;
  CudaUtils::setDevice(did);
  instance->commThdBody();
  delete pta;
  pthread_exit(NULL);
}

void AsyncP2PAtomRand::startCommThd() {
	int did;
	CudaUtils::mycudaGetDevice(&did);
	comm_thd_args *cta = new comm_thd_args(this, did);

  int pcerr = pthread_create(&commTid, NULL, &(AsyncP2PAtomRand::staticCommThdHelper),
                             (void *)cta);
  if (!pcerr) {
    // successfully create the thread
  } else {
    std::cerr << "failed to create comm updates thd" << std::endl;
    exit(1);
  }
}


struct logistics_thd_args {
  AsyncP2PAtomRand *instance;
  int deviceID;
  logistics_thd_args(AsyncP2PAtomRand *_instance, int did) : instance(_instance), deviceID(did) {}
  ~logistics_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

void AsyncP2PAtomRand::logisticsThdBody(){
	  int totalMinibatch = 0;
	  int miniBatchBuf = 0;
	  MPI_Request minibatchRequest;
	  std::cout<<"[AsyncP2PAtomRand r0] logisticsThdBody() started ..."<<std::endl;
	  MPI_Irecv(&miniBatchBuf, 1, MPI_INT, MPI_ANY_SOURCE, minibatchTag, logisticsComm, &minibatchRequest);
	  MPI_Status minibatchStatus;
	  int notifyJobsDoneNum = 0;
	  int _epoch = 1;
	  int _msg[2] = {_epoch, totalMinibatch};
	  while (true) {
		int err=  MPI_Wait(&minibatchRequest, &minibatchStatus);
		int srcRank = minibatchStatus.MPI_SOURCE;
	    totalMinibatch += miniBatchBuf;
	    //std::cout<<"[AsyncP2PAtomRand r0] totalMinibatch:"<<totalMinibatch<<" miniBatchBuf:"<<miniBatchBuf<<std::endl;
	    _epoch = totalMinibatch / minibatchPerEpoch + 1; // epoch starts from 1
	    _msg[0] = _epoch;
	    _msg[1] = totalMinibatch;
	    MPI_Send(&_msg, 2, MPI_INT, srcRank, epochTag, logisticsComm); // 2019-01-19, changed to reflect that we send both epoch and totalmbs
	    if(_epoch > totalEpochs){
	      notifyJobsDoneNum++;
	      std::cout<<"rank "<<srcRank<<" is notified about exiting"<<std::endl;
	      if(notifyJobsDoneNum == worldSize){
		std::cout<<"[AsyncP2PAtomRand r0] logisticsThdBody() exit"<<std::endl;
		return;
	      }	
	    }
	    MPI_Irecv(&miniBatchBuf, 1, MPI_INT, MPI_ANY_SOURCE, minibatchTag, logisticsComm, &minibatchRequest);
	  }

}

void *AsyncP2PAtomRand::staticLogisticsThdHelper(void *voidArgs){
	logistics_thd_args *lta = (logistics_thd_args *)voidArgs;
	  AsyncP2PAtomRand *instance = lta->instance;
	  int did = lta->deviceID;
	  CudaUtils::setDevice(did);
	  instance->logisticsThdBody();
	  delete lta;
	  pthread_exit(NULL);
}

void AsyncP2PAtomRand::startLogisticsThd(){
  int did = 0;
  CudaUtils::mycudaGetDevice(&did);
  logistics_thd_args *lta = new logistics_thd_args(this, did);
	  int pcerr = pthread_create(&logisticsTid, NULL, &(AsyncP2PAtomRand::staticLogisticsThdHelper),
	                             (void *)lta);
	  if (!pcerr) {
	    // successfully create the thread
	  } else {
	    std::cerr << "failed to create logistics thd" << std::endl;
	    exit(1);
	  }
}

/*main thread*/

void AsyncP2PAtomRand::senderMainThdPullWeights(float *weights){
	pthread_mutex_lock(&outstandingMtx);
	while(outstanding == 1){
		pthread_cond_wait(&outstandingCV,&outstandingMtx);
	}
	pthread_mutex_unlock(&outstandingMtx);
	 CudaUtils::memcpyHost2Device(weights, wBuf, elemSz);

}

void AsyncP2PAtomRand::recieverMainThdPullWeights(float *weights){
	pthread_mutex_lock(&recieverAtomMtx);
	CudaUtils::memcpyHost2Device(weights, wBuf, elemSz);
}

void AsyncP2PAtomRand::pullWeights(float *weights) {
	if(sender){
		senderMainThdPullWeights(weights);
	}else{
		recieverMainThdPullWeights(weights);
	}
}

void AsyncP2PAtomRand::senderMainThdPushWeights(float *weights){
	pthread_mutex_lock(&senderPCMtx);
	while(sendMsgCnt == 1){
		pthread_cond_wait(&senderPCEmpty, &senderPCMtx);
	}
	CudaUtils::memcpyDevice2Host(senderQueueBuf, weights, elemSz);
	sendMsgCnt++;
	outstanding++; // note the atomicity of outstanding w.r.t to sender thread is protected via producer-consumer
	                        // happen-before relationship
	pthread_cond_signal(&senderPCFill);
	pthread_mutex_unlock(&senderPCMtx);

}

void AsyncP2PAtomRand::recieverMainThdPushWeights(float *weights){
	 CudaUtils::memcpyDevice2Host(wBuf, weights, elemSz);
	 pthread_mutex_unlock(&recieverAtomMtx);
}


void AsyncP2PAtomRand::pushWeights(float *weights) {
	if(sender){
		senderMainThdPushWeights(weights);
	}else{
		recieverMainThdPushWeights(weights);
	}
	logMiniBatch(); // added on 2017-07-18
}


void AsyncP2PAtomRand::senderExit(){
	// step 1: set senderExitFlag to be true
  //std::cout<<"rank "<<rank<<" sender exiting step 1"<<std::endl;
	pthread_mutex_lock(&senderExitFlagMtx);
	senderExitFlag = true;
	pthread_mutex_unlock(&senderExitFlagMtx);
	pthread_join(commTid, NULL);
	// step 2: barrier on the world, so that recievers will know senders won't trigger communication anymore
	//std::cout<<"rank "<<rank<<" sender exiting step 2"<<std::endl;
	MPI_Barrier(MPI_COMM_WORLD);
	//std::cout<<"rank "<<rank<<" sender exiting step 3"<<std::endl;
	// step3: barrier on the world, so that senders and recievers both agree that they are going to exit
	MPI_Barrier(MPI_COMM_WORLD);
	//std::cout<<"rank "<<rank<<" sender exiting finished"<<std::endl;

}

void AsyncP2PAtomRand::recieverExit(){
  //std::cout<<"[AsynP2PAtom]"<<" recieverExit() beginning"<<std::endl;
	// step1 barrier on the world, so recievers know that senders won't trigger communication anymore
  //std::cout<<"rank "<<rank<<" reciever exiting step 1"<<std::endl;
	MPI_Barrier(MPI_COMM_WORLD);
	//std::cout<<"[AsyncP2PAtomRand]" <<"recieverExit() after first barrier"<<std::endl;
	// step 2 set recieverExitFlag to be true and join the communication thread
	//std::cout<<"rank "<<rank<<" reciever exiting step 2"<<std::endl;
	pthread_mutex_lock(&recieverExitFlagMtx);
	recieverExitFlag = true;
	pthread_mutex_unlock(&recieverExitFlagMtx);
	pthread_join(commTid, NULL);
	//std::cout<<"rank "<<rank<<" commTid joined"<<std::endl;
	if(rank == logisticsMasterRank){
		pthread_join(logisticsTid, NULL);
	}
	//std::cout<<"rank "<<rank<<" reciever exiting step 3"<<std::endl;
	// step 3 whole world does a barrier
	MPI_Barrier(MPI_COMM_WORLD);
	//std::cout<<"rank "<<rank<<" reciever exiting finished"<<std::endl;

}

/**
 * added on 2017-09-18
 * (1) senders:
 */
void AsyncP2PAtomRand::gracefullyExit(){
	if(sender){
		senderExit();
	}else{
		recieverExit();
	}
}

void AsyncP2PAtomRand::logMiniBatch(){
	miniBatch++;
	if(miniBatch%logFreq==0){
		int msg =logFreq;
		MPI_Send(&msg, 1, MPI_INT, logisticsMasterRank, minibatchTag, logisticsComm);
		int _recvMsgs[2] = {-1,-1};
		int _epoch = 0;
		MPI_Status epochStatus;
		MPI_Recv(&_recvMsgs, 2, MPI_INT, logisticsMasterRank, epochTag ,logisticsComm,  &epochStatus);
		epoch = _recvMsgs[0];
		totalMBsRecieved = _recvMsgs[1];
		//std::cout<<"[AsyncP2PAtomRand] epoch"<<epoch<<" totalEpochs"<<totalEpochs<<std::endl;
		if(epoch> totalEpochs){
		  std::cout<<"[AsyncP2PAtomRand]rank "<<rank<<" about to gracefully exit"<<std::endl;
			this->gracefullyExit();
		}
	}
}

int AsyncP2PAtomRand::getEpoch(){
	return epoch;
}

int AsyncP2PAtomRand::getMBs(){
	return totalMBsRecieved;
}

void AsyncP2PAtomRand::setMinibatchPerEpoch(int mbpe){
	minibatchPerEpoch = mbpe;
}





/* end of main thread*/

AsyncP2PAtomRand::~AsyncP2PAtomRand() {
  //delete[] wBuf;
	CudaUtils::mycudaFree(this->wBuf);
  delete[] sendBuf;
  delete[] recvBuf;
  delete[] recieverRankArr;
  if(sender){
	  delete [] senderQueueBuf;
  }
}

} /* namespace dlcomm */
