/*
 * AsyncP2P.h
 *
 *  Created on: Jun 16, 2017
 *      Author: weiz
 */

#ifndef SRC_ASYNCP2P_ASYNCP2P_H_
#define SRC_ASYNCP2P_ASYNCP2P_H_

namespace dlcomm {

/*
 *
 */
class AsyncP2P {
public:
	AsyncP2P(int rank, int worldSize, int elemNum);
		/* send the weights to the neighbors */
		void pushWeights(float *weights);

		/*aggregate weights */
		void pullWeights(float *weights);
	virtual ~AsyncP2P();
};

} /* namespace dlcomm */

#endif /* SRC_ASYNCP2P_ASYNCP2P_H_ */
