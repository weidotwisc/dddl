/*
 * P2PChunkChunk.h
 *
 *  Created on: Mar 17, 2020
 *      Author: weiz
 */

#ifndef SRC_MICRO_P2PChunk_H_
#define SRC_MICRO_P2PChunk_H_
#include "MicroBench.h"
#include <mpi.h>
#include "../utils/Timer.h"
namespace dlcomm {

/*
 * Just send two messages between buffers
 */
class P2PChunk: public MicroBench {
public:
	P2PChunk();
	P2PChunk(int rank, int worldSize, int nBytes, int commPattern);
	void run();
	void report(const char *logFileName);
	virtual ~P2PChunk();
protected:
	void initMemory();
	float* cpu_buf;
	float* snd_buf_1;
	float* recv_buf_1;
	// mpi related
	void initMPIRelated();
	int neighborRank;
	MPI_Request *array_of_requests_snd;
	MPI_Request *array_of_requests_recv;
	MPI_Status   *array_of_statuses_snd;
	MPI_Status   *array_of_statuses_recv;
	int num_chunks;
	int chunk_ptr_offset;
	MPI_Datatype dType;
	MPI_Comm s1Comm;
	int s1Tag;
	MPI_Request *s1Request;
	MPI_Comm r1Comm;
	MPI_Request *r1Request;
	int r1Tag;
	// communication pattern related
	int commPattern;
	int iters;
	// methods to profile

	Timer *commTimer;
	void initTimers();
	void runComm();


};

} /* namespace dlcomm */

#endif /* SRC_MICRO_P2PChunk_H_ */
