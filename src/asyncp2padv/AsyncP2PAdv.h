/*
 * AsyncP2PAdv.h
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#ifndef SRC_ASYNCP2P_ASYNCP2PADV_H_
#define SRC_ASYNCP2P_ASYNCP2PADV_H_
#include <mpi.h>
#include <pthread.h>
namespace dlcomm {

class AsyncP2PAdv {
public:
  AsyncP2PAdv(int rank, int worldSize, int elemNum, int extraLines);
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
  virtual ~AsyncP2PAdv();

private:
  int rank;
  int leftRank;
  int rightRank;
  int *extraRanks; // extraRanks contain everything that are not neighbors
  bool sender;

  int worldSize;
  int elemNum;
  int elemSz;
  void initMPIRelated();
  float *sendBuf1; // on CPU
  float *sendBuf2; // on CPU
  float *sendBuf3;// on CPU, added on 2017-10-23
  float *recvBuf1; // on CPU
  float *recvBuf2; // on CPU
  float *recvBuf3; // on CPU added on 2017-10-23
  float *w;     // on CPU hold my current weights
  float *gBuf; // on CPU hold the copy from calcGrad results
  float *g; // on CPU hold accumulated gradients, which would be applied later
  bool newGradFlag; // mark has a new gradient been calculated
  float *gPrime; // on CPU, the gradients used to call applyGrad in optim.sgd
  float *wPrime; // on CPU, the

  // mpi related
  MPI_Request array_of_requests[3]; // only useful for the 3 IRecvs, left neighbour, right neighbour, and from extra line
  // added on 2017-10-23 to support the extra line
  void fillExtraLines(int _extraLineNumber);
  MPI_Datatype dType;
  MPI_Comm s1Comm;
  int s1Tag;
  MPI_Comm s2Comm;
  int s2Tag;
  MPI_Comm s3Comm; // added on 2017-10-23 for the extra lines
  int s3Tag;

  MPI_Comm r1Comm;
  MPI_Request *r1Request;
  int r1Tag;
  MPI_Comm r2Comm;
  MPI_Request *r2Request;
  int r2Tag;
  MPI_Comm r3Comm; // added on 2017-10-23 for the extra lines
  MPI_Request *r3Request;
  int r3Tag;

    int extraLineTag;// added on 2017-10-23, extra line tag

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
  void recieverThdPrepRespMeta(int idx, float* & recvBuf, float* & sendBuf,
		    int & rTag, MPI_Comm & rComm,
			int & sTag, MPI_Comm & sComm);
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
  int extraLines; // added on 2017-10-23
  int getFurtherestRecieverRank();
  int qSize; // added 2019-01-15, to make the queue size a bit larger
};

} /* namespace dlcomm */

#endif /* SRC_ASYNCP2P_ASYNCP2PADV_H_ */
