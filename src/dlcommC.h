/*
 * dlcomm.h
 *
 *  Created on: Jun 14, 2017
 *      Author: weiz
 */

#ifndef SRC_DLCOMMC_H_
#define SRC_DLCOMMC_H_



#ifdef __cplusplus
extern "C" {
#endif
// plain common mpi
void init();
  void init_mt();
int getRank();
int getWorldSize();
void finalize();

// allreduce
void bcast(float *buf, int cnt);
void allreduce(float *buf, int cnt);


// sync p2p
/*initialize syncp2p*/
void syncp2p_init(int elementNum);
/*syncp2op push and pull weights from neighbors*/
void syncp2p_push_pull_weights(float *weights);


#ifdef __cplusplus
}
#endif



#endif /* SRC_DLCOMMC_H_ */
