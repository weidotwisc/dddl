/*
 * dlcomm.h
 *
 *  Created on: Jun 14, 2017
 *      Author: weiz
 */

#ifndef SRC_DLCOMMC_H_
#define SRC_DLCOMMC_H_

#include <stdbool.h>
#include <stdlib.h>
#ifdef __cplusplus
extern "C" {
#endif

/********************/
/* PLAIN COMMON MPI */
/********************/

void init();
void init_mt();
int getRank();
int getWorldSize();
void finalize();
void bcast(float *buf, int cnt);
void allreduce(float *buf, int cnt);

/***************/
/* SYNC D-PSGD */
/***************/
void syncp2p_init(int elementNum);
void syncp2p_push_pull_weights(float *weights);
void syncp2p_blc_push_pull_weights(float *weights, int elemNum);

/*************************************************/
/* SYNC D-PSGD COMMUNICATION/COMPUTATION OVERLAP */
/*************************************************/
float syncp2padv_scaling_factor = 3.0f; // added 2019-09-25 so half (talk to one side neighbor) and full (talk to two side neighbor) are different
void syncp2padv_init(int elementNum);
void syncp2padv_push_weights(float *weights);
void syncp2padv_pull_weights(float *weights);
void syncp2padv_blc_pull_weights(float *weights, int elemNum);
void syncp2padv_blc_push_weights(float *weights, int elemNum);

/****************/
/* ASYNC D-PSGD */
/****************/
void asyncp2p_init(int elementNum);
void asyncp2p_init_wbuf(float *wBufOnDevice);
void asyncp2p_push_weights(float *weights);
void asyncp2p_pull_weights(float *weights);
int asyncp2p_get_epoch();
void asyncp2p_set_minibatch_per_epoch(int mbpe);
void asyncp2p_set_total_epochs(int _t);

void asyncp2p_blc_pull_weights(float *weights, int elemNum);
void asyncp2p_blc_push_weights(float *weights, int elemNum);
int asyncp2p_blc_get_epoch();
int asyncp2p_blc_get_mbs(); // added 2019-01-19
void asyncp2p_blc_set_minibatch_per_epoch(int mbpe);
void asyncp2p_blc_set_total_epochs(int _t);


/****************/
/* ASYNC D-PSGD  SUPER */
/****************/
void asyncp2psuper_init(int elementNum, int groupSize);
void asyncp2psuper_init_wbuf(float *wBufOnDevice);
void asyncp2psuper_push_weights(float *weights);
void asyncp2psuper_pull_weights(float *weights);
int asyncp2psuper_get_epoch();
void asyncp2psuper_set_minibatch_per_epoch(int mbpe);
void asyncp2psuper_set_total_epochs(int _t);

void asyncp2psuper_blc_pull_weights(float *weights, int elemNum, int groupSize);
void asyncp2psuper_blc_push_weights(float *weights, int elemNum);
int asyncp2psuper_blc_get_epoch();
int asyncp2psuper_blc_get_mbs();
void asyncp2psuper_blc_set_minibatch_per_epoch(int mbpe);
void asyncp2psuper_blc_set_total_epochs(int _t);


  /*******************/
/* ASYNC D-PSGD ADV*/
/****************/
void asyncp2padv_init(int elementNum, int extraLines); // added extraLines on 2017-10-24
void asyncp2padv_init_wbuf(float *wBufOnDevice);
void asyncp2padv_push_gradients(float *gradients);
void asyncp2padv_pull_weights(float *weights);
int asyncp2padv_get_epoch();
void asyncp2padv_set_minibatch_per_epoch(int mbpe);
void asyncp2padv_set_total_epochs(int _t);

void asyncp2padv_blc_init_cpu_optimizer(float lr, float wd, float mom, float lrd, float damp, int nesterov, int elemNum);
void asyncp2padv_blc_pull_weights(float *weights, int elemNum);
void asyncp2padv_blc_push_gradients(float *gradients, int elemNum);
int asyncp2padv_blc_get_epoch();
void asyncp2padv_blc_set_minibatch_per_epoch(int mbpe);
void asyncp2padv_blc_set_total_epochs(int _t);
void asyncp2padv_blc_set_extralines(int _extraLines);
/***************/
/* COMPRESSION */
/***************/
void cc_init(bool onGPU);
void cc_assignCnt(int cnt);
int *cc_bcastCnts();
void cc_assignCompression(float *compression);
float **cc_bcastCompression();
void cc_releaseMem();
void cc_finalize();

/************/
/*optim.sgd*/
/************/
/*******************************************************************************
 * Initialize CPU states
 * lr:float
 * weightDecay:float
 * momentum:float
 * lrd:float
 * damp:float
 * nesterov:int 0,false, 1:true
 * elemNum:int
 *******************************************************************************/
void optim_sgd_set_lr(float lr);
void optim_sgd_set_lrd(float lrd);
void optim_sgd_set_wd(float wd);
void optim_sgd_set_mom(float mom);
void optim_sgd_set_damp(float damp);
void optim_sgd_set_nesterov(bool nesterov);
void optim_sgd_init(size_t elem);
void optim_sgd_print();
void optim_sgd(float *w, float *dfdx);

void p2p_blc_print_tensor(float *data_ptr, int numel);
#ifdef __cplusplus
}
#endif

#endif /* SRC_DLCOMMC_H_ */
