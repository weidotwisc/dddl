/*
 * dlcomm.h
 *
 *  Created on: Jun 14, 2017
 *      Author: weiz
 */

#ifndef SRC_DLCOMMC_H_
#define SRC_DLCOMMC_H_

#include<stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif
// plain common mpi
void init();
  void init_mt();
int getRank();
int getWorldSize();
void finalize();
void bcast(float *buf, int cnt);
void allreduce(float *buf, int cnt);


/* beginning  syncp2p */
/*initialize syncp2p*/
void syncp2p_init(int elementNum);
/*syncp2op push and pull weights from neighbors*/
void syncp2p_push_pull_weights(float *weights);
/* end of  syncp2p*/

/** beginning syncp2padv **/
void syncp2padv_init(int elementNum);
/*push weights to neighbors and recieve and the same time*/
void syncp2padv_push_weights(float *weights);
/*recieve weights from neighbors*/
void syncp2padv_pull_weights(float *weights);
/** end of syncp2padv **/

/** beginning asyncp2p **/
void asyncp2p_init(int elementNum);
void asyncp2p_init_wbuf(float *wBufOnDevice);
/*push weights to neighbors and recieve and the same time*/
void asyncp2p_push_weights(float *weights);
/*recieve weights from neighbors*/
void asyncp2p_pull_weights(float *weights);
/** end of asyncp2p **/

/** beginning of compression **/
void cc_init(bool onGPU);
void cc_assignCnt(int cnt);
int* cc_bcastCnts();
void cc_assignCompression(float *compression);
float** cc_bcastCompression();
void cc_releaseMem();
void cc_finalize();
/** end of compression  **/
  
#ifdef __cplusplus
}
#endif



#endif /* SRC_DLCOMMC_H_ */
