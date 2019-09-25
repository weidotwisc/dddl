/*
 * SyncP2PAdvHalfRand.h
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#ifndef SRC_SYNCP2PADV_SYNCP2PADVHALFRAND_H_
#define SRC_SYNCP2PADV_SYNCP2PADVHALFRAND_H_
#include <mpi.h>
#include <pthread.h>
#include <stdlib.h>
#include "../syncp2padv/SyncP2PAdv.h"
namespace dlcomm {

/*
 * synchronous p2p, w/ pushing weights pull weights in comm thread
 */
class SyncP2PAdvHalfRand : public SyncP2PAdv {
public:
	SyncP2PAdvHalfRand():SyncP2PAdv(){

	}
  SyncP2PAdvHalfRand(int rank, int worldSize, int elemNum);
  /* send the weights to the neighbors */
  void pushWeights(float *weights);

  /*aggregate weights */
  void pullWeights(float *weights);
  virtual ~SyncP2PAdvHalfRand();
private:
  int rank;
  int neighborRank;
  int worldSize;
  int elemNum;
  int elemSz;
  void initMPIRelated();
  float *sendBuf1; // on CPU

  float *recvBuf1; // on CPU

  float *wBuf;     // on CPU hold my current weights

  // mpi related
  MPI_Request array_of_requests[2];
  MPI_Datatype dType;
  MPI_Comm s1Comm;
  int s1Tag;
  MPI_Request *s1Request;
  MPI_Comm r1Comm;
  MPI_Request *r1Request;
  int r1Tag;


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
  void pickNeighbours(int selfRank, int worldSize, int *neighborPtr);
  void setupCommBeforeIRecv(); // setup comm meta variables before calling into Irecvs
  int *randpermArr;


};

} /* namespace dlcomm */

#endif /* SRC_SYNCP2PADV_SYNCP2PADVHALFRAND_H_ */
