/*
 * AsyncP2PAtomSuperRand.cpp
 *
 *  Created on: Mar 17, 2019
 *      Author: weiz
 */

#include <iostream>
#include <string.h>

#include "../cuda/CudaUtils.h"
#include <assert.h>
#include <stdlib.h>

#include "AsyncP2PAtomSuperRand.h"
#define ASYNCP2PATOMSUPERRAND_TAG 5
namespace dlcomm {
#define CUDACHECK(cmd) do {                         \
  cudaError_t e = cmd;                              \
  if( e != cudaSuccess ) {                          \
    printf("Cuda failure %s:%d '%s'\n",             \
        __FILE__,__LINE__,cudaGetErrorString(e));   \
    exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)

#define NCCLCHECK(cmd) do {                         \
  ncclResult_t r = cmd;                             \
  if (r!= ncclSuccess) {                            \
    printf("NCCL failure %s:%d '%s'\n",             \
        __FILE__,__LINE__,ncclGetErrorString(r));   \
    exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)
AsyncP2PAtomSuperRand::AsyncP2PAtomSuperRand(int _rank, int _worldSize, int _elemNum, int _groupSize)
    : worldRank(_rank), worldSize(_worldSize), elemNum(_elemNum), outstanding(0),
      sendMsgCnt(0) , epoch(1),totalEpochs(1), miniBatch(0),senderExitFlag(false), recieverExitFlag(false), totalMBsRecieved(0), groupSize(_groupSize),
	  rank(-1), leftRank(-1),rightRank(-1), logisticsMasterRank(0){
	isSuperLearner = (_rank%_groupSize == 0);
	initNCCLGrp();
	initADPSGDGrp(_elemNum);
	if(isSuperLearner){
		srand48_r(0, &(randBuffer));// note every learner initializeds the same seed, so that they have the same permutation
		// at each iteration, thus can make sure they won't pick the same random learner to talk to!!
		initRecieverRankArr(this->worldSize); // weiz 2019-10-05, note worldSize is already assigned as adpsgdgrpSize in initADPSGDGrp
	}

}



void AsyncP2PAtomSuperRand::initNCCLGrp(){
		// step 1 creates unique nccl ID
		int group = worldRank/groupSize;
		MPI_Comm_split(MPI_COMM_WORLD, group, worldRank, &ncclMPIComm);
		MPI_Comm_size(ncclMPIComm, &groupSize);
		MPI_Comm_rank(ncclMPIComm, &ncclRank);
		NCCLCHECK(ncclGetUniqueId(&ncclID));
		MPI_Bcast(&ncclID, NCCL_UNIQUE_ID_BYTES, MPI_CHAR, 0, ncclMPIComm);

		// step 2 initialize ncclComm
		int ret = ncclCommInitRank(&ncclComm, groupSize, ncclID, ncclRank);
		if(ret != ncclSuccess){
			printf("failed to get proper ncclid\n");
			exit(-1);
		}else{
		  //printf("world_rank %d, group_rank %d, ncclID %d \n", world_rank, group_rank, ncclID);
		}

		// step 3 initialize stream
		CUDACHECK(cudaStreamCreate(&stream));

		// step 4 init cublas handler
		if ( cublasCreate(&blcsnc_cubh) != CUBLAS_STATUS_SUCCESS) {
		      fprintf (stderr,"CUBLAS initialization failed\n");
		      abort();
		}
}

void AsyncP2PAtomSuperRand::initADPSGDGrp(int _elemNum){
	// step 1 split group so that group leaders are in the same group
	int group = worldRank%groupSize;
	MPI_Comm_split(MPI_COMM_WORLD, group, worldRank, &adpsgdMPIComm); // note we need everyone in comm_world to call split because it is a blocking call on the first communicator
	if(!isSuperLearner){
	  return;
	}
	MPI_Comm_size(adpsgdMPIComm, &adpsgdGrpSize);
	MPI_Comm_rank(adpsgdMPIComm, &adpsgdRank);
	// step 2 init mem buffers, pthreads and mpi related
	this->rank = adpsgdRank;// we use rank as the adpsgdRank
	this->worldSize = adpsgdGrpSize; // note we make worldsize as adpsgdGrpSize, 2019-10-05, weiz

	sender = ((rank % 2 == 1) ? true : false); // odd  rank is sender, even rank is reciever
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

void AsyncP2PAtomSuperRand::initRecieverRankArr(int _worldSize){
	this->recieversNum = (int) ceil((float) _worldSize / (float) 2);
	this->recieverRankArr = new int[recieversNum];
	for(int i = 0; i < recieversNum; ++i){
		recieverRankArr[i] = i*2;
	}
}

int AsyncP2PAtomSuperRand::pickAReciever(){
	//int idx = rand() % recieversNum;
	//int r = recieverRankArr[idx];
	drand48_r(&randBuffer, &randValue);
	int randValueScaled = randValue * (int) (worldSize/2); // randValued scaled is [0, worldsize/2-1]
	int dist = 1+randValueScaled*2; // dist is [1, 3,5,7,worldisze-1]
	int r = (rank + dist) % worldSize;
	//printf("%d picked %d \n", rank, r);
	std::cout<<"r"<<rank<<" picked r"<<r<<std::endl;
	return r;
}

void AsyncP2PAtomSuperRand::initWBuf(float *weightsOnDevice) {
	assert(isSuperLearner);
  std::cout<<"[AsyncP2PAtomSuperRand] initWbuf about to cpy device to host"<<std::endl;
  CudaUtils::memcpyDevice2Host(wBuf, weightsOnDevice, elemSz);
// modified on 2019-02-01 so that initWBuf is the call that will start the comm thds
  	std::cout<<"[AsyncP2PAtomSuperRand] about to start comm thd"<<std::endl;
  	startCommThd(); // bug fix on 2018-01-29, makes sure that comm threads are started after the weights are properly initialized
  	std::cout<<"[AsyncP2PAtomSuperRand] after start comm thd"<<std::endl;
  	if(rank == logisticsMasterRank){ // 2019-03-17 rank now means the rank within the adpsgd super learner group
  	  startLogisticsThd();
  	}
  	std::cout<<"[AsyncP2PAtomSuperRand] after start logistics thd"<<std::endl;
}

void AsyncP2PAtomSuperRand::initMPIRelated() {
	// step1 msgs between neighbors
  rRequest = &array_of_requests[0];
  dType = MPI_FLOAT;
  sComm = adpsgdMPIComm;
  sTag = ASYNCP2PATOMSUPERRAND_TAG;
  rComm = adpsgdMPIComm;
  rTag = ASYNCP2PATOMSUPERRAND_TAG;

  // step 2 logistics
  MPI_Comm_dup(adpsgdMPIComm, &logisticsComm);
  minibatchTag = 1;
  epochTag = 2;
  logisticsMasterRank = 0;
}

void AsyncP2PAtomSuperRand::initPthreadRelated() {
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
  AsyncP2PAtomSuperRand *instance;
  int deviceID;
  comm_thd_args(AsyncP2PAtomSuperRand *_instance, int did) : instance(_instance), deviceID(did) {} //2019-02-01, setDeviceID in comm thread
  ~comm_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

/**
 * wBuf = (sendBuf+recvBuf)/2
 * sender doesn't need lock protection as atomicity is protected by "outstanding" (var) happen-before relationship
 * reciever's atomicity is protected via the caller(i.e. recieverThdBody)
 */
void AsyncP2PAtomSuperRand::avgWeights(float * __restrict__ sendBuf, float * __restrict__ recvBuf) {
 
#ifndef __APPLE__
#pragma omp parallel for 
#endif
  for (int i = 0; i < elemNum; ++i) {
    wBuf[i] = (sendBuf[i] + recvBuf[i]) / 2;
  }

}

void AsyncP2PAtomSuperRand::recieverThdBody() {
	MPI_Irecv(recvBuf, elemNum, dType, MPI_ANY_SOURCE, rTag, rComm, rRequest);

  int idx=0;
  MPI_Status status;
  int flag = 0;
  int toAckNum = 1; // weiz 2019-10-05, it was 2 before, i think it should be 1
  while (true) {

	  int err = MPI_Testany(toAckNum, array_of_requests, &idx, &flag, &status);
	  if(flag){
		  int srcRank = status.MPI_SOURCE;
		  int recvTag = status.MPI_TAG;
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

void AsyncP2PAtomSuperRand::_senderSend(int idx) {
  //if(idx ==0){ return;} 
  //if(rand()%2 != 0) return;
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
  avgWeights(sBuf, rBuf);
}

void AsyncP2PAtomSuperRand::senderThdBody() {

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
    printf("recieverRank for r%d is r%d \n", rank, recieverRank);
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

void AsyncP2PAtomSuperRand::commThdBody() {
  if (sender) {
    senderThdBody();
  } else {
    recieverThdBody();
  }
}

void *AsyncP2PAtomSuperRand::staticCommThdHelper(void *voidArgs) {
  comm_thd_args *pta = (comm_thd_args *)voidArgs;
  AsyncP2PAtomSuperRand *instance = pta->instance;
  int did = pta->deviceID;
  CudaUtils::setDevice(did);
  instance->commThdBody();
  delete pta;
  pthread_exit(NULL);
}

void AsyncP2PAtomSuperRand::startCommThd() {
	int did;
	CudaUtils::mycudaGetDevice(&did);
	comm_thd_args *cta = new comm_thd_args(this, did);

  int pcerr = pthread_create(&commTid, NULL, &(AsyncP2PAtomSuperRand::staticCommThdHelper),
                             (void *)cta);
  if (!pcerr) {
    // successfully create the thread
  } else {
    std::cerr << "failed to create comm updates thd" << std::endl;
    exit(1);
  }
}


struct logistics_thd_args {
  AsyncP2PAtomSuperRand *instance;
  int deviceID;
  logistics_thd_args(AsyncP2PAtomSuperRand *_instance, int did) : instance(_instance), deviceID(did) {}
  ~logistics_thd_args() {
    // do nothing, just reclaim this struct's pointer
  }
};

void AsyncP2PAtomSuperRand::logisticsThdBody(){
	  int totalMinibatch = 0;
	  int miniBatchBuf = 0;
	  MPI_Request minibatchRequest;
	  std::cout<<"[AsyncP2PAtomSuperRand r0] logisticsThdBody() started ..."<<std::endl;
	  MPI_Irecv(&miniBatchBuf, 1, MPI_INT, MPI_ANY_SOURCE, minibatchTag, logisticsComm, &minibatchRequest);
	  MPI_Status minibatchStatus;
	  int notifyJobsDoneNum = 0;
	  int _epoch = 1;
	  int _msg[2] = {_epoch, totalMinibatch};
	  while (true) {
		int err=  MPI_Wait(&minibatchRequest, &minibatchStatus);
		int srcRank = minibatchStatus.MPI_SOURCE;
	    totalMinibatch += miniBatchBuf;
	    //std::cout<<"[AsyncP2PAtomSuperRand r0] totalMinibatch:"<<totalMinibatch<<" miniBatchBuf:"<<miniBatchBuf<<std::endl;
	    _epoch = totalMinibatch / minibatchPerEpoch + 1; // epoch starts from 1
	    _msg[0] = _epoch;
	    _msg[1] = totalMinibatch;
	    // if(totalMinibatch % 100 == 0){
	    //   printf("[AsyncP2PAtomSuperRand] has processed %d minibatches \n", totalMinibatch);
	    // }
		
	    MPI_Send(&_msg, 2, MPI_INT, srcRank, epochTag, logisticsComm); // 2019-01-19, changed to reflect that we send both epoch and totalmbs
	    if(_epoch > totalEpochs){
	      notifyJobsDoneNum++;
	      if(notifyJobsDoneNum == adpsgdGrpSize){// 2019-03-17, used to be worldSize now we only need to notify adpsgdGrpSize learners 
		std::cout<<"[AsyncP2PAtomSuperRand r0] logisticsThdBody() exit"<<std::endl;
		return;
	      }	
	    }
	    MPI_Irecv(&miniBatchBuf, 1, MPI_INT, MPI_ANY_SOURCE, minibatchTag, logisticsComm, &minibatchRequest);
	  }

}

void *AsyncP2PAtomSuperRand::staticLogisticsThdHelper(void *voidArgs){
	logistics_thd_args *lta = (logistics_thd_args *)voidArgs;
	  AsyncP2PAtomSuperRand *instance = lta->instance;
	  int did = lta->deviceID;
	  CudaUtils::setDevice(did);
	  instance->logisticsThdBody();
	  delete lta;
	  pthread_exit(NULL);
}

void AsyncP2PAtomSuperRand::startLogisticsThd(){
  int did = 0;
  CudaUtils::mycudaGetDevice(&did);
  logistics_thd_args *lta = new logistics_thd_args(this, did);
	  int pcerr = pthread_create(&logisticsTid, NULL, &(AsyncP2PAtomSuperRand::staticLogisticsThdHelper),
	                             (void *)lta);
	  if (!pcerr) {
	    // successfully create the thread
	  } else {
	    std::cerr << "failed to create logistics thd" << std::endl;
	    exit(1);
	  }
}

/*main thread*/

void AsyncP2PAtomSuperRand::senderMainThdPullWeights(float *weights){
	pthread_mutex_lock(&outstandingMtx);
	while(outstanding == 1){
		pthread_cond_wait(&outstandingCV,&outstandingMtx);
	}
	pthread_mutex_unlock(&outstandingMtx);
	 CudaUtils::memcpyHost2Device(weights, wBuf, elemSz);

}

void AsyncP2PAtomSuperRand::recieverMainThdPullWeights(float *weights){
	pthread_mutex_lock(&recieverAtomMtx);
	CudaUtils::memcpyHost2Device(weights, wBuf, elemSz);
}

void AsyncP2PAtomSuperRand::pullWeights(float *weights) {
	if(isSuperLearner){
		if(sender){
			senderMainThdPullWeights(weights);
		}else{
			recieverMainThdPullWeights(weights);
		}
	}
	NCCLCHECK(ncclBroadcast(weights,weights,elemNum,ncclFloat32,0, ncclComm,stream)); // 2019-03-17, use a nccl bcast to get weights back
}

void AsyncP2PAtomSuperRand::senderMainThdPushWeights(float *weights){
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

void AsyncP2PAtomSuperRand::recieverMainThdPushWeights(float *weights){
	 CudaUtils::memcpyDevice2Host(wBuf, weights, elemSz);
	 pthread_mutex_unlock(&recieverAtomMtx);
}


void AsyncP2PAtomSuperRand::pushWeights(float *weights) {
	// step 1, nccl allreduce on weights, and average by dividing by groupSize
	NCCLCHECK(ncclAllReduce(weights,weights,elemNum,ncclFloat32,ncclSum, ncclComm,stream));
	float scale = 1.0f / (float) groupSize;
	int stride = 1;
	cublasSscal(blcsnc_cubh,elemNum,&scale,weights,stride);
	// step 2 super learner communication; non-super learner get the epoch, mbs info
	if(isSuperLearner){
		if(sender){
			senderMainThdPushWeights(weights);
		}else{
			recieverMainThdPushWeights(weights);
		}
		logMiniBatch(); // added on 2017-07-18
	}else{ // non-superlearner get epoch and mbs info
		MPI_Bcast(&epoch, 1, MPI_INT, 0, ncclMPIComm); // added on 2019-03-17, so all other learners in the group can see epoch
		MPI_Bcast(&totalMBsRecieved, 1, MPI_INT, 0, ncclMPIComm);
	}
}


void AsyncP2PAtomSuperRand::senderExit(){
	// step 1: set senderExitFlag to be true
  std::cout<<"rank "<<rank<<" sender exiting step 1"<<std::endl;
	pthread_mutex_lock(&senderExitFlagMtx);
	senderExitFlag = true;
	pthread_mutex_unlock(&senderExitFlagMtx);
	pthread_join(commTid, NULL);
	// step 2: barrier on the world, so that recievers will know senders won't trigger communication anymore
	std::cout<<"rank "<<rank<<" sender exiting step 2"<<std::endl;
	MPI_Barrier(adpsgdMPIComm); // 2019-03-17, it used to be MPI_COMM_WORLD
	std::cout<<"rank "<<rank<<" sender exiting step 3"<<std::endl;
	// step3: barrier on the world, so that senders and recievers both agree that they are going to exit
	MPI_Barrier(adpsgdMPIComm);  // 2019-03-17, it used to be MPI_COMM_WORLD
	std::cout<<"rank "<<rank<<" sender exiting finished"<<std::endl;

}

void AsyncP2PAtomSuperRand::recieverExit(){
  //std::cout<<"[AsynP2PAtom]"<<" recieverExit() beginning"<<std::endl;
	// step1 barrier on the world, so recievers know that senders won't trigger communication anymore
  std::cout<<"rank "<<rank<<" reciever exiting step 1"<<std::endl;
	MPI_Barrier(adpsgdMPIComm); // 2019-03-17, it used to be MPI_COMM_WORLD
	//std::cout<<"[AsyncP2PAtomSuperRand]" <<"recieverExit() after first barrier"<<std::endl;
	// step 2 set recieverExitFlag to be true and join the communication thread
	std::cout<<"rank "<<rank<<" reciever exiting step 2"<<std::endl;
	pthread_mutex_lock(&recieverExitFlagMtx);
	recieverExitFlag = true;
	pthread_mutex_unlock(&recieverExitFlagMtx);
	pthread_join(commTid, NULL);
	std::cout<<"rank "<<rank<<" commTid joined"<<std::endl;
	if(rank == logisticsMasterRank){
		pthread_join(logisticsTid, NULL);
	}
	std::cout<<"rank "<<rank<<" reciever exiting step 3"<<std::endl;
	// step 3 whole world does a barrier
	MPI_Barrier(adpsgdMPIComm); // 2019-03-17, it used to be MPI_COMM_WORLD
	std::cout<<"rank "<<rank<<" reciever exiting finished"<<std::endl;

}

/**
 * added on 2017-09-18
 * (1) senders:
 */
void AsyncP2PAtomSuperRand::gracefullyExit(){
	if(sender){
		senderExit();
	}else{
		recieverExit();
	}
}

void AsyncP2PAtomSuperRand::logMiniBatch(){
	miniBatch+=groupSize; // 2019-03-17, it used to be ++, since each logging is group size of batches, now it is +=groupSize
	if(miniBatch%logFreq==0){
	  int msg =logFreq*groupSize; // 2019-03-17, N.B., msg is how many batches this push includes
		MPI_Send(&msg, 1, MPI_INT, logisticsMasterRank, minibatchTag, logisticsComm);
		int _recvMsgs[2] = {-1,-1};
		int _epoch = 0;
		MPI_Status epochStatus;
		MPI_Recv(&_recvMsgs, 2, MPI_INT, logisticsMasterRank, epochTag ,logisticsComm,  &epochStatus);
		epoch = _recvMsgs[0];
		totalMBsRecieved = _recvMsgs[1];
		//std::cout<<"[AsyncP2PAtomSuperRand] epoch"<<epoch<<" totalEpochs"<<totalEpochs<<std::endl;
		MPI_Bcast(&epoch, 1, MPI_INT, 0, ncclMPIComm); // added on 2019-03-17, so all other learners in the group can see epoch
		MPI_Bcast(&totalMBsRecieved, 1, MPI_INT, 0, ncclMPIComm);
		
		if(epoch> totalEpochs){
		  //std::cout<<"[AsyncP2PAtomSuperRand]rank "<<rank<<" about to gracefully exit"<<std::endl;
			this->gracefullyExit();
		}
	}
}

int AsyncP2PAtomSuperRand::getEpoch(){
	return epoch;
}

int AsyncP2PAtomSuperRand::getMBs(){
	return totalMBsRecieved;
}

void AsyncP2PAtomSuperRand::setMinibatchPerEpoch(int mbpe){
	minibatchPerEpoch = mbpe;
}





/* end of main thread*/

AsyncP2PAtomSuperRand::~AsyncP2PAtomSuperRand() {
  if(isSuperLearner){
	  CudaUtils::mycudaFree(this->wBuf); // even though wBuf is allocated on cpu, we used cuda mem allcoator, so we use cudafree here
	  delete[] sendBuf1;
	  delete[] sendBuf2;
	  delete[] recvBuf1;
	  delete[] recvBuf2;
	  if(sender){
		  delete [] senderQueueBuf;
	  }
  }
}

} /* namespace dlcomm */
