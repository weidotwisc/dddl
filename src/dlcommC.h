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
void init();
int getRank();
void allreduce(float *buf, int cnt);

void finalize();
#ifdef __cplusplus
}
#endif



#endif /* SRC_DLCOMMC_H_ */
