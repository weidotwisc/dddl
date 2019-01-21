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
#include <ctime>
namespace dlcomm {

AsyncP2PAdv::AsyncP2PAdv(int _rank, int _worldSize, int _elemNum, int _extraLines)
    : rank(_rank), worldSize(_worldSize), elemNum(_elemNum) , extraLines(_extraLines),epoch(1), miniBatch(0),
	  senderExitFlag(false), recieverExitFlag(false){
  leftRank = (_rank + _worldSize - 1) % _worldSize;
  rightRank = (_rank + 1) % _worldSize;
  sender = ((rank % 2 == 1) ? true : false); // odd-ranks are senders
  //rank is sender, even rank is reciever
  // nice property single learner also works! because it is a reciever and dont
  // have to send any weights out
  logFreq = 1;
  // allocate memory
  elemSz = _elemNum * sizeof(float);
  this->sendBuf1 = new float[_elemNum]();
  this->sendBuf2 = new float[_elemNum]();
  this->sendBuf3 = new float[_elemNum]();
  this->recvBuf1 = new float[_elemNum]();
  this->recvBuf2 = new float[_elemNum]();
  this->recvBuf3 = new float[_elemNum]();
  this->w = new float[_elemNum](); // the weights copy main thd
  this->g = new float[_elemNum](); // the accumulated gradients, need be reset as 0
  this->gBuf = new float[_elemNum](); // host buffer to copy g from gpu
  this->gPrime = new float[_elemNum](); // a copy of gradients to call optim.sgd
  this->wPrime = new float[_elemNum](); // a copy of weights to call optim.sgd
  if(_extraLines > 0){ // added on 2017-12-13, to make sure only fill extralines when it is needed
	  fillExtraLines(_extraLines);
  }
  this->qSize=1; // added on 2019-01-15, so that we allow a bit more staleness
  initMPIRelated();
  initPthreadRelated();
  
  gossipy = true;
  //gossipy = false; // 2019-01-15 forced to false see if it hurts convergence for speech workload
  std::cout<<"AsyncP2PAdv constructor called with elemSz:"<<elemSz<<" qSize:"<<qSize<<" gossipy:"<<gossipy<<std::endl;
}

void AsyncP2PAdv::fillExtraLines(int _extraLineNumber){
	extraRanks = new int[_extraLineNumber];
	// step 1 find the furtherest *reciever* rank
	int _furtherestRank = ((rank +worldSize/2) % worldSize);
	if(_furtherestRank % 2 ==1){  // we want a reciever, i.e. must be even-id
		_furtherestRank++;
		if(_furtherestRank == worldSize){
			_furtherestRank = (worldSize%2==1)?worldSize-1:worldSize-2;
		}
		extraRanks[0] = _furtherestRank;
	}
	std::cout<<"[S/R] rank "<<rank<<" furtherestRank"<<_furtherestRank<<std::endl;
	// step 2
	// TODO: fill other extraRanks
	if(_extraLineNumber == 3){ // added on 2017-10-26
	  int step = worldSize / 4;
	  int forward = (rank + step) % worldSize;
	  if(forward % 2 == 1) forward++; // make it an even number
	  if(forward == worldSize) forward = 0;
	  int backward = (rank - step + worldSize) % worldSize;
	  if(backward % 2 == 1) backward++; // make it an even number
	  if(backward == worldSize) backward = 0;
	  extraRanks[1] = forward;
	  extraRanks[2] = backward;
	  std::cout<<"[S/R] rank "<<rank<<" forward:"<<forward<<" backward:"<<backward<<std::endl;
	}
	
}

void AsyncP2PAdv::initWBuf(float *weightsOnDevice) {
  std::cout<<"AsyncP2PADV::initW Buf w:"<<w<<" weightsOnDevice:"<<weightsOnDevice<<" elemSz:"<<elemSz<<std::endl;
  CudaUtils::memcpyDevice2Host(w, weightsOnDevice, elemSz);
  std::cout<<"AsyncP2PADV::initW Buf wPrime:"<<wPrime<<" weightsOnDevice:"<<weightsOnDevice<<" elemSz:"<<elemSz<<std::endl;
  CudaUtils::memcpyDevice2Host(wPrime, weightsOnDevice, elemSz); // at beginning, w'=w
  if(rank == logisticsMasterRank){
 	  startLogisticsThd();
   }
  startCommThd(); // fix only start communication threads when bcast is properly done 2018-01-22

   
}



void AsyncP2PAdv::initMPIRelated() {
	// step 0 initialize extraLineTag
	extraLineTag = worldSize; // 2017-10-23
	// step1 msgs between neighbors
  r1Request = &array_of_requests[0];
  r2Request = &array_of_requests[1];
  r3Request = &array_of_requests[2];
  dType = MPI_FLOAT;
  s1Comm = MPI_COMM_WORLD;
  s1Tag = rank;
  s2Comm = MPI_COMM_WORLD;
  s2Tag = rank;
  s3Comm = MPI_COMM_WORLD;
  s3Tag = extraLineTag;
  r1Comm = MPI_COMM_WORLD;
  r1Tag = leftRank;
  r2Comm = MPI_COMM_WORLD;
  r2Tag = rightRank;
  r3Comm = MPI_COMM_WORLD;
  r3Tag = extraLineTag;
  //extraLines = 1; // 2017-10-24, number of extraLines (1) set to be 1 atm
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
	pthread_cond_init(&pushGradientsEmptyCV, NULL);
	if(sender){
		pthread_mutex_init(&senderExitFlagMtx, NULL);
	}else{
		pthread_mutex_init(&recieverExitFlagMtx, NULL);
	}
	pushGradientsCnt = 0;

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
 * w = (sendBuf+recvBuf)/2, used by both sender and reciever
 */
void AsyncP2PAdv::avgWeights(float * __restrict__ sendBuf, float * __restrict__ recvBuf) {

#ifndef __APPLE__
#pragma omp parallel for simd
#endif
  for (int i = 0; i < elemNum; ++i) {
    w[i] = (sendBuf[i] + recvBuf[i]) / 2;
  }

}

/**
 * given index from the Irecv array, prepare the responding mpi calls metadata
 */
void AsyncP2PAdv::recieverThdPrepRespMeta(int idx, float* & recvBuf, float* & sendBuf,
		int & rTag, MPI_Comm & rComm,
		int & sTag, MPI_Comm & sComm){
	switch(idx){
	case 0: // recieve from left neighbor
		recvBuf = recvBuf1;
		sendBuf = sendBuf1;
		rTag = r1Tag;
		rComm = r1Comm;
		sTag = s1Tag;
		sComm = s1Comm;
		break;
	case 1:
		recvBuf = recvBuf2;
		sendBuf = sendBuf2;
		rTag = r2Tag;
		rComm = r2Comm;
		sTag = s2Tag;
		sComm = s2Comm;
		break;
	case 2:
		recvBuf = recvBuf3;
		sendBuf = sendBuf3;
		rTag = r3Tag;
		rComm = r3Comm;
		sTag = s3Tag;
		sComm = s3Comm;
		break;
	default:
		break;
	}
}

void AsyncP2PAdv::recieverThdBody() {
  // register two Irecvs first
  MPI_Irecv(recvBuf1, elemNum, dType, leftRank, r1Tag, r1Comm, r1Request);
  MPI_Irecv(recvBuf2, elemNum, dType, rightRank, r2Tag, r2Comm, r2Request);
  if(extraLines > 0){
	  MPI_Irecv(recvBuf3, elemNum, dType,  MPI_ANY_SOURCE, r3Tag, r3Comm, r3Request);
  }
  int idx;
  MPI_Status status;
  int toAckNum = 2 + extraLines;
  int flag=0;

  /* reciever thread response meta data*/
  float *recvBuf = NULL;
  float *sendBuf = NULL;
  int rTag = -1;
  int sTag = -1;
  MPI_Comm rComm = MPI_COMM_WORLD;
  MPI_Comm sComm = MPI_COMM_WORLD;
  /* end of reciever thread response meta data*/

  while (true) {
	int err=  MPI_Testany(toAckNum, array_of_requests, &idx, &flag, &status);
    if(flag){ // recieved something, avg weights
    	    // prepare mpi metadata
    		int srcRank = status.MPI_SOURCE;
    		// prepare all the response meta data
		
    		recieverThdPrepRespMeta(idx, recvBuf, sendBuf, rTag, rComm, sTag, sComm);
		
    		pthread_mutex_lock(&pullWeightsMtx);
		
    		memcpy(sendBuf, w, elemSz);
    		MPI_Send(sendBuf, elemNum, dType, srcRank, sTag, sComm);
    		avgWeights(sendBuf, recvBuf);
    		pthread_mutex_unlock(&pullWeightsMtx);
		
    		MPI_Irecv(recvBuf, elemNum, dType, MPI_ANY_SOURCE, rTag, rComm,
    				&array_of_requests[idx]); // 2017-10-24, note the MPI_ANY_source used to be srcRank
		
		flag = 0; // i dont think we really need this, but lets try
    }
     // check if there is any update
    	bool updated = false;

    	// try updates, breaks into two atomic regions: region1 get gradients if any; region 2 apply weight updats
    	pthread_mutex_lock(&pushGradientsMtx);
	
    	if(pushGradientsCnt == 0){ // no incoming gradients
    		pthread_mutex_unlock(&pushGradientsMtx);
    	}else{
    		OPTIM::sgd(wPrime, w, g); // we assume that sgd takes much longer than just memcpy,
    		pushGradientsCnt--;
    		updated = true;
    		pthread_cond_signal(&pushGradientsEmptyCV);
    	 	pthread_mutex_unlock(&pushGradientsMtx);
    	}
	
    	if(updated){
    		pthread_mutex_lock(&pullWeightsMtx);
    		memcpy(w, wPrime, elemSz);
    		pthread_mutex_unlock(&pullWeightsMtx);
    	}
    	//usleep(1); // sleep 1 microsecond
	
    	pthread_mutex_lock(&recieverExitFlagMtx);
    	if(recieverExitFlag){
    		pthread_mutex_unlock(&recieverExitFlagMtx);
		return;
    	}
    	pthread_mutex_unlock(&recieverExitFlagMtx);

  }// while(true)
}

void AsyncP2PAdv::_senderSend(int idx) {
  /*std::clock_t start;
  double duration;
  start = std::clock();*/
  // step 1 send to my neighbour
  float *sBuf;
  int dest, tag;
  MPI_Comm comm;
  
  if (idx == 0) {
    sBuf = sendBuf1;
    dest = leftRank;
    tag = s1Tag;
    comm = s1Comm;
  } else if(idx == 1) {
    sBuf = sendBuf2;
    dest = rightRank;
    tag = s2Tag;
    comm = s2Comm;
  }else{ // added on 2017-10-24
	  sBuf = sendBuf3;
	  //printf("idx %d, extraRanks %08x \n", idx, extraRanks);
	  dest = extraRanks[idx-2];
	  tag = s3Tag;
	  comm = s3Comm;
  }
  
  MPI_Send(sBuf, elemNum, dType, dest, tag, comm);
  //std::cout<<"step 1 is finished "<<std::endl;
  // step 2 recieve from my neighbour
  float *rBuf;
  int source;
  MPI_Status status;
  
  if (idx == 0) {
    rBuf = recvBuf1;
    source = leftRank;
    tag = r1Tag;
    comm = r1Comm;
  } else if(idx == 1){
    rBuf = recvBuf2;
    source = rightRank;
    tag = r2Tag;
    comm = r2Comm;
  }else{
	  rBuf = recvBuf3;
	  source = extraRanks[idx-2];
	  tag = r3Tag;
	  comm = r3Comm;
  }
  
  MPI_Recv(rBuf, elemNum, dType, source, tag, comm, &status);
  /*duration = ( std::clock() - start ) / (double) CLOCKS_PER_SEC;
    std::cout<<"rank"<<rank<<"_sendSend "<<elemSz<<" bytes in "<<duration<<"seconds"<<std::endl;*/
  //std::cout<<"step 2 is finished "<<std::endl;
  // step 3 average weights
  pthread_mutex_lock(&pullWeightsMtx);
  avgWeights(sBuf, rBuf);
  pthread_mutex_unlock(&pullWeightsMtx);
  // std::cout<<"step 3 is finished "<<std::endl;
}

void AsyncP2PAdv::senderThdBody() {
  int targetIdx = 0;
  while (true) {
	  // step 1, send, recieve and average
	bool updated = false;
	pthread_mutex_lock(&pushGradientsMtx);
	
	if(pushGradientsCnt == 0){
		pthread_mutex_unlock(&pushGradientsMtx);
	}else{
		OPTIM::sgd(wPrime, w, g);
		updated = true;
		pushGradientsCnt--;
		pthread_cond_signal(&pushGradientsEmptyCV);
		pthread_mutex_unlock(&pushGradientsMtx);
	}
	
	if(gossipy || updated){ // send weights
	  //std::cout<<"updated"<<updated<<std::endl;

		float *buf = NULL;
		if(targetIdx == 0){ // TODO we should use an array to index here
			buf = sendBuf1;
		}else if(targetIdx == 1){
			buf = sendBuf2;
		}else{
			buf = sendBuf3;
		}

		if(updated){ // use updated weights
			memcpy(buf, wPrime, elemSz);
		}else{
			memcpy(buf, w, elemSz); // use averaged weights
		}
		_senderSend(targetIdx);
		targetIdx = (targetIdx + 1) % (2+extraLines); // 2017-10-24
	}
	
	//usleep(1); // sleep for 1 microsecond
	pthread_mutex_lock(&senderExitFlagMtx);
	if(senderExitFlag){
		pthread_mutex_unlock(&senderExitFlagMtx);
		//pthread_exit(NULL);
		return;
	}
	pthread_mutex_unlock(&senderExitFlagMtx);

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
	  int notifyJobsDoneNum = 0;
	  int _epoch = 1;
	  while (true) {
		int err=  MPI_Wait(&minibatchRequest, &minibatchStatus);
		int srcRank = minibatchStatus.MPI_SOURCE;
	    totalMinibatch += miniBatchBuf;
	    _epoch = totalMinibatch / minibatchPerEpoch + 1; // epoch starts from 1
	    //std::cout<<"In logisticsThdBody _epoch "<<_epoch<<" and total epochs "<<totalEpochs<<std::endl;
	    MPI_Send(&_epoch, 1, MPI_INT, srcRank, epochTag, logisticsComm);
	    if(_epoch > totalEpochs){
	      notifyJobsDoneNum++;
	      if(notifyJobsDoneNum == worldSize){
		return;
	      }	
	    }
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
	  int pcerr = pthread_create(&logisticsTid, NULL, &(AsyncP2PAdv::staticLogisticsThdHelper),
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
	while(pushGradientsCnt == qSize){
		pthread_cond_wait(&pushGradientsEmptyCV,&pushGradientsMtx	);
	}
	CudaUtils::memcpyDevice2Host(g, grad, elemSz);
	pushGradientsCnt++;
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
	while(pushGradientsCnt == qSize){
		pthread_cond_wait(&pushGradientsEmptyCV,&pushGradientsMtx	);
	}
	CudaUtils::memcpyDevice2Host(g, grad, elemSz);
	pushGradientsCnt++;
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
	  gossipy = true;
	  //gossipy = false; // 2019-01-15, force gossipy to be false, and test if it hurts convergence for speech workload
		senderMainThdPushGradients(gradients);
	}else{
		recieverMainThdPushGradients(gradients);
	}
	
	logMiniBatch(); // added on 2017-07-18
	
}


void AsyncP2PAdv::senderExit(){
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

void AsyncP2PAdv::recieverExit(){
	// step1 barrier on the world, so recievers know that senders won't trigger communication anymore
  //std::cout<<"rank "<<rank<<" reciever exiting step 1"<<std::endl;
	MPI_Barrier(MPI_COMM_WORLD);
	// step 2 set recieverExitFlag to be true and join the communication thread
	//std::cout<<"rank "<<rank<<" reciever exiting step 2"<<std::endl;
	pthread_mutex_lock(&recieverExitFlagMtx);
	recieverExitFlag = true;
	pthread_mutex_unlock(&recieverExitFlagMtx);
	pthread_join(commTid, NULL);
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
void AsyncP2PAdv::gracefullyExit(){
	if(sender){
		senderExit();
	}else{
		recieverExit();
	}
}

/*end of main thread */


/* logistics logic, in main thread*/
void AsyncP2PAdv::logMiniBatch(){
	miniBatch++;
	if(miniBatch%logFreq==0){
		int msg =logFreq;
		MPI_Send(&msg, 1, MPI_INT, logisticsMasterRank, minibatchTag, logisticsComm);
		int _epoch = 0;
		MPI_Status epochStatus;
		MPI_Recv(&_epoch, 1, MPI_INT, logisticsMasterRank, epochTag ,logisticsComm,  &epochStatus);
		epoch = _epoch;
		if(epoch> totalEpochs){
			this->gracefullyExit();
		}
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
  delete[] sendBuf3;
  delete[] recvBuf1;
  delete[] recvBuf2;
  delete[] recvBuf3;

}

} /* namespace dlcomm */
