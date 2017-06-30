/*
 * dlcommC.cpp
 *
 *  Created on: Jun 14, 2017
 *      Author: weiz
 */

#include "dlcommC.h"
#include "asyncp2p/AsyncP2P.h"
#include "compression/CC.h"
#include "syncp2p/SyncP2P.h"
#include "syncp2padv/SyncP2PAdv.h"
#include <iostream>
#include <mpi.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif
//////// Section of common MPI calls /////////////////
void init() { MPI_Init(NULL, NULL); }
void init_mt() {
  int provided, claimed;
  MPI_Init_thread(0, 0, MPI_THREAD_MULTIPLE,
                  &provided); // just ask for  MPI_THREAD_MULTIPLE for now
  if (provided < MPI_THREAD_MULTIPLE) {
    std::cerr << " the provided level MPI thread support is " << provided
              << std::endl;
    exit(1);
  }
  //std::cout << "MPI thread support is at level " << provided << std::endl;
}
int getRank() {
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}
int getWorldSize() {
  int world_size;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  return world_size;
}
void finalize() { MPI_Finalize(); }

////// Section of allreduce /////////////
void bcast(float *buffer, int count) {
  MPI_Bcast(buffer, count, MPI_FLOAT, 0, MPI_COMM_WORLD);
}

void allreduce(float *buf, int count) {
  MPI_Allreduce(MPI_IN_PLACE, buf, count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
}

/** Section of SyncP2P */
dlcomm::SyncP2P *syncP2P;
void syncp2p_init(int elemenNum) {
  int rank = getRank();
  int worldSize = getWorldSize();
  syncP2P = new dlcomm::SyncP2P(rank, worldSize, elemenNum);
}
void syncp2p_push_pull_weights(float *weights) {
  syncP2P->pushAndPullWeights(weights);
}
/* end of section SyncP2P */

/** Section of SyncP2PAdv */
dlcomm::SyncP2PAdv *syncP2PAdv;
void syncp2padv_init(int elemenNum) {
  int rank = getRank();
  int worldSize = getWorldSize();
  syncP2PAdv = new dlcomm::SyncP2PAdv(rank, worldSize, elemenNum);
}
void syncp2padv_push_weights(float *weights) {
  syncP2PAdv->pushWeights(weights);
}
void syncp2padv_pull_weights(float *weights) {
  syncP2PAdv->pullWeights(weights);
}
/* end of section SyncP2PAdv */

/** Section of SyncP2PAdv */
dlcomm::AsyncP2P *asyncP2P;
void asyncp2p_init(int elemenNum) {
  int rank = getRank();
  int worldSize = getWorldSize();
  asyncP2P = new dlcomm::AsyncP2P(rank, worldSize, elemenNum);
}

void asyncp2p_init_wbuf(float *wBufOnDevice) {
  asyncP2P->initWBuf(wBufOnDevice);
}
void asyncp2p_push_weights(float *weights) { asyncP2P->pushWeights(weights); }
void asyncp2p_pull_weights(float *weights) { asyncP2P->pullWeights(weights); }
/* end of section SyncP2PAdv */

/** CC section **/
dlcomm::CC *cc;
void cc_init(bool onGPU) {
  cc = new dlcomm::CC();
  cc->init(onGPU);
}
void cc_assignCnt(int cnt) { cc->assignCnt(cnt); }
int *cc_bcastCnts() { return cc->bcastCnts(); }
void cc_assignCompression(float *compression) {
  cc->assignCompression(compression);
}
float **cc_bcastCompression() { return cc->bcastCompression(); }
void cc_releaseMem() { cc->releaseMem(); }
void cc_finalize() { cc->finalize(); }
/** end of CC section **/

#ifdef __cplusplus
}
#endif
