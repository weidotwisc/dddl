/*
 * MicroBench.h
 *
 *  Created on: Feb 24, 2020
 *      Author: weiz
 */

#ifndef SRC_MICRO_MICROBENCH_H_
#define SRC_MICRO_MICROBENCH_H_

namespace dlcomm {

/*
 *
 */
class MicroBench {
public:
	MicroBench();
	MicroBench(int rank, int worldSize, int nbytes);
	virtual void run()=0;
	virtual void report(const char *logFileName)=0;
	virtual ~MicroBench();
protected:
	int nbytes;
	int nElems;
	int rank;
	int worldSize;
};

} /* namespace dlcomm */

#endif /* SRC_MICRO_MICROBENCH_H_ */
