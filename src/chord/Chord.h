/*
 * Chord.h
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#ifndef SRC_ASYNCP2P_ASYNCP2PADV_H_
#define SRC_ASYNCP2P_ASYNCP2PADV_H_
#include <mpi.h>
#include <pthread.h>
#include<vector>
namespace dlcomm {

class Chord {
public:
  Chord(int rank, int worldSize, int elemNum);
  // at the very beginning, copy the weights from device to wBuf on host
  void initWBuf(float *weightsOnDevice);

  void pushGradients(float *gradients);

  /*aggregate weights */
  void pullWeights(float *weights);

  /* get epoch */
  int getEpoch();
  void setMinibatchPerEpoch(int mbpe);
  void set_total_epochs(int _t){totalEpochs = _t;}
  /*gracefully exit*/
  void gracefullyExit();
  virtual ~Chord();

private:
  int rank;
  int leftRank;
  int rightRank;
  bool sender;

  int worldSize;
  int elemNum;
  int elemSz;
  void initMPIRelated();
  float *sendBuf3; // on CPU
  float *recvBuf3; // on CPU
  float *w;     // on CPU hold my current weights
  float *gBuf; // on CPU hold the copy from calcGrad results
  float *g; // on CPU hold accumulated gradients, which would be applied later
  bool newGradFlag; // mark has a new gradient been calculated
  float *gPrime; // on CPU, the gradients used to call applyGrad in optim.sgd
  float *wPrime; // on CPU, the

  // mpi related

  MPI_Datatype dType;
  MPI_Comm s3Comm;
  int s3Tag;


  MPI_Comm r3Comm;
  MPI_Request *r3Request;
  MPI_Request _r3Request;
  int r3Tag;


  /* logistics */
  int epoch;
  int miniBatch;
  void logMiniBatch();
  MPI_Comm logisticsComm; // logisitics communicator
  int minibatchTag; // send minibatch
  int epochTag; //  recv epoch
  int logisticsMasterRank; // rank of the logistics server
  int minibatchPerEpoch;
  int totalEpochs;  // how many epochs to run
  void logisticsThdBody();
  static void *staticLogisticsThdHelper(void *voidArgs);
  void startLogisticsThd();
  pthread_t logisticsTid;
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

  pthread_mutex_t pullWeightsMtx;
  pthread_mutex_t pushGradientsMtx;
  pthread_cond_t pushGradientsFillCV;
  pthread_cond_t pushGradientsEmptyCV;
  int pushGradientsCnt;
  void senderMainThdPullWeights(float *weights);
  void senderMainThdPushGradients(float *gradients);
  void recieverMainThdPullWeights(float *weights);
  void recieverMainThdPushGradients(float *gradients);
  pthread_mutex_t senderExitFlagMtx;
  bool senderExitFlag;
  void senderExit();
  pthread_mutex_t recieverExitFlagMtx;
  bool recieverExitFlag;
  void recieverExit();
  /*end of main thread*/

  bool gossipy;
  int logFreq;
  std::vector<int> chord; // a list of neighbours that one shall talk to
  int chordIdx;
  int chordSz;
  void initMyChord(int rank, int sz);
};

} /* namespace dlcomm */

#endif /* SRC_ASYNCP2P_ASYNCP2PADV_H_ */
