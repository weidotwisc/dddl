/*
 * AsyncP2PAtomRand.h
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#ifndef SRC_ASYNCP2P_ASYNCP2PATOMRAND_H_
#define SRC_ASYNCP2P_ASYNCP2PATOMRAND_H_
#include <mpi.h>
#include <pthread.h>
#include "../asyncp2patom/AsyncP2PAtom.h"
#include <stdlib.h>
#define ASYNCP2PATOMRAND_TAG 4
namespace dlcomm {

class AsyncP2PAtomRand : public AsyncP2PAtom {
public:
  AsyncP2PAtomRand(int rank, int worldSize, int elemNum);
  // at the very beginning, copy the weights from device to wBuf on host
  void initWBuf(float *weightsOnDevice);
  /* send the weights to the neighbors */
  void pushWeights(float *weights);

  /*aggregate weights */
  void pullWeights(float *weights);

  /* get epoch */
  int getEpoch();
  /* get minibatches procsses*/
  int getMBs(); // added 2019-01-19
  void setMinibatchPerEpoch(int mbpe);
  void set_total_epochs(int _t){totalEpochs = _t;}
  virtual ~AsyncP2PAtomRand();

private:
  int rank;
  int neighborRank; // 2019-07-31, neighborrank is the neighbor that is involved in communication for this iteration weiz
  bool sender; // odd rank is sender, even rank is reciever, so when there is only one learner in the system, it is a passive reciever, and the algorithm still works. If this only one learner is sender, then it doesn't have reciever logic, it will hang at the very beginning

  int worldSize;
  int elemNum;
  int elemSz;
  int *recieverRankArr;
  int recieversNum;
  void initMPIRelated();
  float *sendBuf; // on CPU

  float *recvBuf; // on CPU

  float *wBuf;     // on CPU hold my current weights

  // mpi related
  MPI_Request array_of_requests[1]; // only useful for the two IRecvs
  MPI_Datatype dType;
  MPI_Comm sComm;
  int sTag;

  MPI_Comm rComm;
  MPI_Request *rRequest;
  int rTag;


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
  void initRecieverRankArr(int _worldSize);
  int pickAReciever(); // added 2019-07-31, weiz randomly pick a reciever rank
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
  struct drand48_data randBuffer;
  double randValue;
};

} /* namespace dlcomm */

#endif /* SRC_ASYNCP2P_ASYNCP2PATOMRAND_H_ */
