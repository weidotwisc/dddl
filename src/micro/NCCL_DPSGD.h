/*
 * NCCL.h
 *
 *  Created on: Feb 28, 2020
 *      Author: weiz
 */

#ifndef SRC_MICRO_NCCL_DPSGD_H_
#define SRC_MICRO_NCCL_DPSGD_H_
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <cublas_v2.h>
#include "nccl.h"
#include "MicroBench.h"
#include "../utils/Timer.h"
namespace dlcomm {

/*
 * Use NCCL to do the pairwise averaing in DPSGD, weiz 2022-05-04
 */
class NCCL_DPSGD : public MicroBench{
public:
	NCCL_DPSGD();
	NCCL_DPSGD(int rank, int worldSize, int nBytes);
	void run();
	void report(const char *logFileName);
	virtual ~NCCL_DPSGD();
protected:
	// memory related
	float *cpu_buf;
	float *gpu_buf;
	void initMemory();
	// nccl related
	ncclUniqueId ncclID;
	ncclComm_t ncclComm;
	cudaStream_t ncclStream;
	void initNCCLRelated();
	// timer related
	Timer* allreduceTimer;
};

} /* namespace dlcomm */

#endif /* SRC_MICRO_NCCL_H_ */
