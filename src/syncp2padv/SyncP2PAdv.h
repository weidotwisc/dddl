/*
 * SyncP2PAdv.h
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#ifndef SRC_SYNCP2PADV_SYNCP2PADV_H_
#define SRC_SYNCP2PADV_SYNCP2PADV_H_
#include <mpi.h>
#include <pthread.h>
namespace dlcomm {

/*
 * synchronous p2p, w/ pushing weights pull weights in comm thread
 */
class SyncP2PAdv {
public:
	SyncP2PAdv(){
		// provide a default constructor so that the inherited class will be happy calling this constructor and doesnt have to call the real parent constructor, which starts
		// the communication threads
	}
  SyncP2PAdv(int rank, int worldSize, int elemNum);
  /* send the weights to the neighbors */
  virtual void pushWeights(float *weights); // weiz 2019-09-09, make it virtual, so the derived class can do lazy binding

  /*aggregate weights */
  virtual void pullWeights(float *weights);
  virtual ~SyncP2PAdv();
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

};

} /* namespace dlcomm */

#endif /* SRC_SYNCP2PADV_SYNCP2PADV_H_ */
