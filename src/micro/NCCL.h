/*
 * NCCL.h
 *
 *  Created on: Feb 28, 2020
 *      Author: weiz
 */

#ifndef SRC_MICRO_NCCL_H_
#define SRC_MICRO_NCCL_H_
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <cublas_v2.h>
#include "nccl.h"
#include "MicroBench.h"
namespace dlcomm {

/*
 *
 */
class NCCL : public MicroBench{
public:
	NCCL();
	NCCL(int rank, int worldSize, int nBytes);
	void run();
	virtual ~NCCL();
protected:
	// memory related
	float *cpu_buffer;
	float *gpu_buffer;
	void initMemory();
	// nccl related
	ncclUniqueId ncclID;
	ncclComm_t ncclComm;
	cudaStream_t ncclStream;
	void initNCCLRelated();
};

} /* namespace dlcomm */

#endif /* SRC_MICRO_NCCL_H_ */
