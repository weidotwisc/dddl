/*
 * Chord.cpp
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#include "Chord.h"
#include "utils/OPTIM.h"
#include "utils/MathUtils.h"
#include <iostream>
#include <unistd.h>
#include <assert.h>
#include <string.h>
#include <unistd.h>
#include "../cuda/CudaUtils.h"
namespace dlcomm {

Chord::Chord(int _rank, int _worldSize, int _elemNum)
    : rank(_rank), worldSize(_worldSize), elemNum(_elemNum) , epoch(1), miniBatch(0),
	  senderExitFlag(false), recieverExitFlag(false){
  leftRank = (_rank + _worldSize - 1) % _worldSize;
  rightRank = (_rank + 1) % _worldSize;
  sender = ((rank % 2 == 1) ? true : false); // odd-ranks are senders
  if(sender){
	  initMyChord(_rank, _worldSize);
	  chordIdx=0;
	  chordSz = chord.size();
  }
  //rank is sender, even rank is reciever
  // nice property single learner also works! because it is a reciever and dont
  // have to send any weights out
  logFreq = 1;
  // allocate memory
  elemSz = _elemNum * sizeof(float);

  this->sendBuf3 = new float[_elemNum]();
  this->recvBuf3 = new float[_elemNum]();
  this->w = new float[_elemNum](); // the weights copy main thd
  this->g = new float[_elemNum](); // the accumulated gradients, need be reset as 0
  this->gBuf = new float[_elemNum](); // host buffer to copy g from gpu
  this->gPrime = new float[_elemNum](); // a copy of gradients to call optim.sgd
  this->wPrime = new float[_elemNum](); // a copy of weights to call optim.sgd

  initMPIRelated();
  initPthreadRelated();

  gossipy = true;
}



void Chord::initWBuf(float *weightsOnDevice) {
  CudaUtils::memcpyDevice2Host(w, weightsOnDevice, elemSz);
  CudaUtils::memcpyDevice2Host(wPrime, weightsOnDevice, elemSz); // at beginning, w'=w
  // fix, only when buffer was properly bcast we will start all the communcation threads
  if(rank == logisticsMasterRank){
 	  startLogisticsThd();
   }
  startCommThd();

  

    //sleep(10); // added on 2018-01-23 so that all the threads are properly up-running, because the higher-up torch code does a bcast
}



void Chord::initMPIRelated() {

  int extraLineTag = worldSize; // changed on 2018-01-22 so that we use tag worldSize instead zero
  r3Request = &_r3Request;
  dType = MPI_FLOAT;
  s3Comm = MPI_COMM_WORLD;
  s3Tag = extraLineTag;
  r3Comm = MPI_COMM_WORLD;
  r3Tag = extraLineTag;

  // step 2 logistics
  MPI_Comm_dup(MPI_COMM_WORLD, &logisticsComm);
  minibatchTag = 1;
  epochTag = 2;
  logisticsMasterRank = 0;
}

void Chord::initPthreadRelated() {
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
  Chord *instance;
  comm_thd_args(Chord *_instance) : instance(_instance) {}
  ~comm_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

/**
 * w = (sendBuf+recvBuf)/2, used by both sender and reciever
 */
void Chord::avgWeights(float *sendBuf, float *recvBuf) {

#ifndef __APPLE__
#pragma omp parallel for
#endif
  for (int i = 0; i < elemNum; ++i) {
    w[i] = (sendBuf[i] + recvBuf[i]) / 2;
  }

}



void Chord::recieverThdBody() {

	MPI_Irecv(recvBuf3, elemNum, dType,  MPI_ANY_SOURCE, r3Tag, r3Comm, r3Request);

  int idx;
  MPI_Status status;
  int flag=0;

  /* reciever thread response meta data*/
  float *recvBuf = recvBuf3;
  float *sendBuf = sendBuf3;
  int rTag = r3Tag;
  int sTag = s3Tag;
  MPI_Comm rComm = MPI_COMM_WORLD;
  MPI_Comm sComm = MPI_COMM_WORLD;
  /* end of reciever thread response meta data*/

  while (true) {

	int err =  MPI_Test(r3Request, &flag, &status);
    if(flag){ // recieved something, avg weights
    	    // prepare mpi metadata
    		int srcRank = status.MPI_SOURCE;
    		// prepare all the response meta data



    		pthread_mutex_lock(&pullWeightsMtx);
    		memcpy(sendBuf, w, elemSz);
    		MPI_Send(sendBuf, elemNum, dType, srcRank, sTag, sComm);
    		avgWeights(sendBuf, recvBuf);
    		pthread_mutex_unlock(&pullWeightsMtx);

    		MPI_Irecv(recvBuf, elemNum, dType, MPI_ANY_SOURCE, rTag, rComm,
    				r3Request); // 2017-10-24, note the MPI_ANY_source used to be srcRank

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

void Chord::_senderSend(int idx) {
  /*std::clock_t start;
  double duration;
  start = std::clock();*/
  // step 1 send to my target
  float *sBuf = sendBuf3;
  int dest = chord.at(idx);
  int tag = s3Tag;
  MPI_Comm comm = s3Comm;
  MPI_Send(sBuf, elemNum, dType, dest, tag, comm);

  // step 2 recieve from my target
  float *rBuf = recvBuf3;
  int source = dest;
  MPI_Status status;
  comm = r3Comm;
  MPI_Recv(rBuf, elemNum, dType, source, tag, comm, &status);
  //duration = ( std::clock() - start ) / (double) CLOCKS_PER_SEC;
  //std::cout<<"rank"<<rank<<"_sendSend "<<elemSz<<" bytes in "<<duration<<"seconds"<<std::endl;
  /*(if(rank == 1){
      double _s = 200000;
      
      usleep(_s);
      }*/
  // step 3 average weights
  pthread_mutex_lock(&pullWeightsMtx);
  avgWeights(sBuf, rBuf);
  pthread_mutex_unlock(&pullWeightsMtx);

}

/**
 * Init senders "chord", i.e., the recievers it should talk to
 */
void Chord::initMyChord(int rank, int sizeOfWorld){
	assert(sizeOfWorld > 3);
	// step 1 create the template starting from the original point 0
	std::vector<int> leftCircle;
	std::vector<int> rightCircle;
	int step = 2;
	int orig = 0 ;
	int left = sizeOfWorld-1;
	int right = 1;
	while(left>=right){
		leftCircle.push_back(left);
		if(right != left && ((left - right) > (sizeOfWorld/2)) ){
			rightCircle.push_back(right);
		}
		step = step * 2;
		left = sizeOfWorld - (step-1); // note make sure the reciever is of even rank, when sender is odd rank
		right = orig+ (step-1); // note make sure the reciever is of even rank, when sender is odd rank
	      

	}


	// step 2 rotate the chord clockwise by rank

	std::vector<int>::iterator it1 = leftCircle.begin();
	std::vector<int>::iterator it2 = rightCircle.begin();
	for(; it1 != leftCircle.end() && it2 != rightCircle.end(); it1++,it2++ ){
		int _left = (*it1+rank)%sizeOfWorld;
		int _right = (*it2 + rank) % sizeOfWorld;
		chord.push_back(_left);
		chord.push_back(_right);
	}
	while(it1 != leftCircle.end()){
		int _left = (*it1+rank)%sizeOfWorld;
		chord.push_back(_left);
		it1++;
	}
	while(it2 != rightCircle.end()){
		int _right = (*it2+rank) % sizeOfWorld;
		chord.push_back(_right);
		it2++;
	}
	std::cout<<"Chord of r"<<rank<<": ";
	for(int i = 0; i < chord.size(); ++i){
		std::cout<<"r"<<chord[i]<<" ";
	}
	std::cout<<std::endl;

}

// TODO from here!!
void Chord::senderThdBody() {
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

		float *buf = sendBuf3;  // sender buffer

		if(updated){ // use updated weights
			memcpy(buf, wPrime, elemSz);
		}else{
			memcpy(buf, w, elemSz); // use averaged weights
		}
		_senderSend(targetIdx);
		targetIdx = (targetIdx + 1) % (chord.size()); // 2018-01-20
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

void Chord::commThdBody() {
  if (sender) {
    senderThdBody();
  } else {
    recieverThdBody();
  }
}

void *Chord::staticCommThdHelper(void *voidArgs) {
  comm_thd_args *pta = (comm_thd_args *)voidArgs;
  Chord *instance = pta->instance;
  instance->commThdBody();
  delete pta;
  pthread_exit(NULL);
}

void Chord::startCommThd() {
  comm_thd_args *cta = new comm_thd_args(this);
  int pcerr = pthread_create(&commTid, NULL, &(Chord::staticCommThdHelper),
                             (void *)cta);
  if (!pcerr) {
    // successfully create the thread
  } else {
    std::cerr << "failed to create comm updates thd" << std::endl;
    exit(1);
  }
}


struct logistics_thd_args {
  Chord *instance;
  logistics_thd_args(Chord *_instance) : instance(_instance) {}
  ~logistics_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

void Chord::logisticsThdBody(){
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

void *Chord::staticLogisticsThdHelper(void *voidArgs){
	logistics_thd_args *lta = (logistics_thd_args *)voidArgs;
	  Chord *instance = lta->instance;
	  instance->logisticsThdBody();
	  delete lta;
	  pthread_exit(NULL);
}

void Chord::startLogisticsThd(){
	logistics_thd_args *lta = new logistics_thd_args(this);
	  int pcerr = pthread_create(&logisticsTid, NULL, &(Chord::staticLogisticsThdHelper),
	                             (void *)lta);
	  if (!pcerr) {
	    // successfully create the thread
	  } else {
	    std::cerr << "failed to create logistics thd" << std::endl;
	    exit(1);
	  }
}

/*main thread*/

void Chord::senderMainThdPullWeights(float *weights){
	pthread_mutex_lock(&pullWeightsMtx);
	CudaUtils::memcpyHost2Device(weights, w, elemSz);
	pthread_mutex_unlock(&pullWeightsMtx);
}





void Chord::senderMainThdPushGradients(float *grad){
	pthread_mutex_lock(&pushGradientsMtx);
	while(pushGradientsCnt == 1){
		pthread_cond_wait(&pushGradientsEmptyCV,&pushGradientsMtx	);
	}
	CudaUtils::memcpyDevice2Host(g, grad, elemSz);
	pushGradientsCnt++;
	pthread_mutex_unlock(&pushGradientsMtx);
}

/**
 * atomically copy weights from gpu to cpu
 */
void Chord::recieverMainThdPullWeights(float *weights){
	pthread_mutex_lock(&pullWeightsMtx);
	CudaUtils::memcpyHost2Device(weights, w, elemSz);
	pthread_mutex_unlock(&pullWeightsMtx);
}

/**
 * accmulate gradients
 */
void Chord::recieverMainThdPushGradients(float *grad){
	pthread_mutex_lock(&pushGradientsMtx);
	while(pushGradientsCnt == 1){
		pthread_cond_wait(&pushGradientsEmptyCV,&pushGradientsMtx	);
	}
	CudaUtils::memcpyDevice2Host(g, grad, elemSz);
	pushGradientsCnt++;
	pthread_mutex_unlock(&pushGradientsMtx);


}


void Chord::pullWeights(float *weights) {
	if(sender){
		senderMainThdPullWeights(weights);
	}else{
		recieverMainThdPullWeights(weights);
	}
}

void Chord::pushGradients(float *gradients) {
	if(sender){
		senderMainThdPushGradients(gradients);
	}else{
		recieverMainThdPushGradients(gradients);
	}
	logMiniBatch(); // added on 2017-07-18
}


void Chord::senderExit(){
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

void Chord::recieverExit(){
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
void Chord::gracefullyExit(){
	if(sender){
		senderExit();
	}else{
		recieverExit();
	}
}

/*end of main thread */


/* logistics logic*/
void Chord::logMiniBatch(){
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

int Chord::getEpoch(){
	return epoch;
}

void Chord::setMinibatchPerEpoch(int mbpe){
	minibatchPerEpoch = mbpe;
}

/*end of logistics logic*/




/* end of main thread*/

Chord::~Chord() {
  delete[] w;
  delete[] wPrime;
  delete[] g;
  delete[] gBuf;
  delete[] gPrime;
  delete[] sendBuf3;
  delete[] recvBuf3;

}

} /* namespace dlcomm */
