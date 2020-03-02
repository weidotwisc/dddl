/*
 * P2PHalf.h
 *
 *  Created on: Feb 24, 2020
 *      Author: weiz
 */

#ifndef SRC_MICRO_P2PHALF_H_
#define SRC_MICRO_P2PHALF_H_
#include "MicroBench.h"
#include <mpi.h>
#include "../utils/Timer.h"
namespace dlcomm {

/*
 *
 */
class P2PHalf : public MicroBench{
public:
	P2PHalf();
	P2PHalf(int rank, int worldSize, int nBytes, int commPattern);
	void run();
	void report(const char *logFileName);
	virtual ~P2PHalf();
protected:
	void initMemory();
	float* gpu_buf;
	float* cpu_buf;
	float* snd_buf_1;
	float* recv_buf_1;
	// mpi related
	void initMPIRelated();
	int neighborRank;
	MPI_Request array_of_requests[2];
	MPI_Status   array_of_statuses[2];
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
	Timer *d2hTimer;
	Timer *commTimer;
	Timer *sumTimer;
	Timer *h2dTimer;
	Timer *barrierTimer;
	void initTimers();
	void runD2HCpy();
	void runComm();
	void runBarrier();
	void runSum();
	void runH2DCpy();
};

} /* namespace dlcomm */

#endif /* SRC_MICRO_P2PHALF_H_ */
