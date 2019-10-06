/*
 * AsyncP2PAtomSuper.h
 *
 *  Created on: Mar 17, 2019
 *      Author: weiz
 */

#ifndef SRC_ASYNCP2P_ASYNCP2PATOMSUPER_H_
#define SRC_ASYNCP2P_ASYNCP2PATOMSUPER_H_
#include <mpi.h>
#include <pthread.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <cublas_v2.h>
#include "nccl.h"
namespace dlcomm {

class AsyncP2PAtomSuper {
public:
	AsyncP2PAtomSuper(){}
  AsyncP2PAtomSuper(int rank, int worldSize, int elemNum, int groupSize);
  // at the very beginning, copy the weights from device to wBuf on host
  virtual void initWBuf(float *weightsOnDevice);
  /* send the weights to the neighbors */
  virtual void pushWeights(float *weights);

  /*aggregate weights */
  virtual void pullWeights(float *weights);

  /* get epoch */
  virtual int getEpoch();
  /* get minibatches procsses*/
  virtual int getMBs(); // added 2019-01-19
  virtual void setMinibatchPerEpoch(int mbpe);
  virtual void set_total_epochs(int _t){totalEpochs = _t;}
  virtual ~AsyncP2PAtomSuper();

private:
  int rank; // not the world rank, but the rank in adpsgd super learner group, meaning changed on 2019-03-17
  int leftRank;
  int rightRank;
  bool sender;

  int worldSize;
  int elemNum;
  int elemSz;
  void initMPIRelated();
  float *sendBuf1; // on CPU
  float *sendBuf2; // on CPU
  float *recvBuf1; // on CPU
  float *recvBuf2; // on CPU
  float *wBuf;     // on CPU hold my current weights

  // mpi related
  MPI_Request array_of_requests[2]; // only useful for the two IRecvs
  MPI_Datatype dType;
  MPI_Comm s1Comm;
  int s1Tag;
  // MPI_Request *s1Request; // in asyncp2p we dont do isend
  MPI_Comm s2Comm;
  int s2Tag;
  // MPI_Request *s2Request; // in asyncp2p we dont do Isend
  MPI_Comm r1Comm;
  MPI_Request *r1Request;
  int r1Tag;
  MPI_Comm r2Comm;
  MPI_Request *r2Request;
  int r2Tag;

  /* logistics */
  int epoch;
  int miniBatch;
  void logMiniBatch();
  MPI_Comm logisticsComm; // logisitics communicator
  int minibatchTag; // send minibatch
  int epochTag; //  recv epoch
  int logisticsMasterRank; // rank of the logistics server
  int minibatchPerEpoch;
  int totalEpochs;
  int totalMBsRecieved; // for all the learners that recieved total MBs from the logistics master

  void logisticsThdBody();
  static void *staticLogisticsThdHelper(void *voidArgs);
  void startLogisticsThd();
  pthread_t logisticsTid;
  void senderExit();
  void recieverExit();
  void gracefullyExit();

  pthread_mutex_t senderExitFlagMtx;
    bool senderExitFlag;
    pthread_mutex_t recieverExitFlagMtx;
    bool recieverExitFlag;
  /* end of logistics */

  // pthread related
  void initPthreadRelated();
  pthread_t commTid;

  void avgWeights(float *senfBuf, float *recvBuf);
  /// reciever learner
  void recieverThdBody();
  // sender learner
  void _senderSend(int idx);
  void senderThdBody();

  void commThdBody();

  static void *staticCommThdHelper(void *voidArgs);
  void startCommThd();

  /*main thread*/

  pthread_mutex_t recieverAtomMtx;

  int outstanding;
  pthread_mutex_t outstandingMtx;
  pthread_cond_t outstandingCV;


  int sendMsgCnt;
  float *senderQueueBuf;
  pthread_mutex_t senderPCMtx;
  pthread_cond_t senderPCFill;
  pthread_cond_t senderPCEmpty;
  void senderMainThdPullWeights(float *weights);
  void senderMainThdPushWeights(float *weights);
  void recieverMainThdPullWeights(float *weights);
  void recieverMainThdPushWeights(float *weights);
  /*main thread*/
  int logFreq;

  /*starting of group ADPSGD 2019-03-17*/
  bool isSuperLearner; // is this a group leader that is involved in the mpi calls
  int worldRank;
  int ncclRank;
  int adpsgdRank;
  int groupSize; // added on 2019-03-17
  int adpsgdGrpSize;
  MPI_Comm ncclMPIComm; // every gpu must belongs to a ncclComm
  MPI_Comm adpsgdMPIComm; // only super learner has a meaningful Comm
  ncclUniqueId ncclID;
  ncclComm_t ncclComm;
  cudaStream_t stream;
  cublasHandle_t blcsnc_cubh;
  void initNCCLGrp(); // the learners within the nccl group
  void initADPSGDGrp(int _elemCnt); // the super learner group, the ranks and default comm into
  /*end of group ADPSGD 2019-0317*/
};

} /* namespace dlcomm */

#endif /* SRC_ASYNCP2P_ASYNCP2PATOMSUPER_H_ */
