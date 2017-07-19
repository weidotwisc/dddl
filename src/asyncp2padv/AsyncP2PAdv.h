/*
 * AsyncP2PAdv.h
 *
 *  Created on: Jul 19, 2017
 *      Author: weiz
 */

#ifndef SRC_ASYNCP2PADV_ASYNCP2PADV_H_
#define SRC_ASYNCP2PADV_ASYNCP2PADV_H_

namespace dlcomm {

/*
 *
 */
class AsyncP2PAdv {
public:
	AsyncP2PAdv(int rank, int worldSize, int elemNum);
	  	 // at the very beginning, copy the weights from device to wBuf on host
	  void initWBuf(float *weightsOnDevice);
	  /* push gradients to the comm thd to apply update */
	  void pushGradients(float *gradients);

	  /*aggregate weights */
	  void pullWeights(float *weights);

	  /* get epoch */
	  int getEpoch();
	void setMinibatchPerEpoch(int mbpe);
	virtual ~AsyncP2PAdv();
};

} /* namespace dlcomm */

#endif /* SRC_ASYNCP2PADV_ASYNCP2PADV_H_ */
