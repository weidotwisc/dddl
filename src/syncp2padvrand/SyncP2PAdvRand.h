/*
 * SyncP2PAdvRand.h
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#ifndef SRC_SYNCP2PADV_SYNCP2PADVRAND_H_
#define SRC_SYNCP2PADV_SYNCP2PADVRAND_H_
#include <mpi.h>
#include <pthread.h>
#include <stdlib.h>
#include "../syncp2padv/SyncP2PAdv.h"
namespace dlcomm {

/*
 * synchronous p2p, w/ pushing weights pull weights in comm thread
 */
class SyncP2PAdvRand : public SyncP2PAdv {
public:
	SyncP2PAdvRand():SyncP2PAdv(){

	}
  SyncP2PAdvRand(int rank, int worldSize, int elemNum);
  /* send the weights to the neighbors */
  void pushWeights(float *weights);

  /*aggregate weights */
  void pullWeights(float *weights);
  virtual ~SyncP2PAdvRand();
private:
  int rank;
  int leftRank;
  int rightRank;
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
  MPI_Request array_of_requests[4];
  MPI_Datatype dType;
  MPI_Comm s1Comm;
  int s1Tag;
  MPI_Request *s1Request;
  MPI_Comm s2Comm;
  int s2Tag;
  MPI_Request *s2Request;
  MPI_Comm r1Comm;
  MPI_Request *r1Request;
  int r1Tag;
  MPI_Comm r2Comm;
  MPI_Request *r2Request;
  int r2Tag;

  // comm thd related
  void initPthreadRelated();
  pthread_t commTid;
  void _pushWeights();
  void commThdBody();
  void initCommThd();
  static void *staticCommThdHelper(void *voidArgs);
  void startCommThd();
  pthread_mutex_t pushMtx;
  pthread_cond_t pushCV;
  int pushCnt;
  pthread_mutex_t pullMtx;
  pthread_cond_t pullCV;
  int pullCnt;
  struct drand48_data randBuffer; // added 2019-08-12
  double randValue; // added 2019-08-12
  void pickNeighbours(int selfRank, int worldSize, int *leftPtr, int *rightPtr);
  void setupCommBeforeIRecv(); // setup comm meta variables before calling into Irecvs
  int *randpermArr;


};

} /* namespace dlcomm */

#endif /* SRC_SYNCP2PADV_SYNCP2PADVRAND_H_ */
