/*
 * SyncP2P.h
 *
 *  Created on: Jun 14, 2017
 *      Author: weiz
 */

#ifndef SRC_SYNCP2P_SYNCP2P_H_
#define SRC_SYNCP2P_SYNCP2P_H_
#include <mpi.h>
#include "../utils/Timer.h"
#define WEIZ_PROFILING 1
namespace dlcomm {

class SyncP2P {
public:
  SyncP2P(int rank, int worldSize, int elemNum);
  void pushAndPullWeights(float *weights);
  virtual ~SyncP2P();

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

#ifdef WEIZ_PROFILING
  Timer *d2hTimer;
  Timer *sndTimer;
  Timer *sumTimer;
  Timer *h2dTimer;
  Timer *irecvTimer;
#endif
};

} /* namespace dlcomm */

#endif /* SRC_SYNCP2P_SYNCP2P_H_ */
