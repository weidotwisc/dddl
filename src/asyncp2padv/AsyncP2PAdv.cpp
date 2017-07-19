/*
 * AsyncP2PAdv.cpp
 *
 *  Created on: Jul 19, 2017
 *      Author: weiz
 */

#include "AsyncP2PAdv.h"

namespace dlcomm {


AsyncP2PAdv::AsyncP2PAdv(int rank, int worldSize, int elemNum){
	// TODO
}

void AsyncP2PAdv::initWBuf(float *weightsOnDevice){
		  //TODO
}

void AsyncP2PAdv::pushGradients(float *gradients){
	// TODO
}

	  /*aggregate weights */
void AsyncP2PAdv::pullWeights(float *weights){
	// TODO
}

/* get epoch */
int AsyncP2PAdv::getEpoch(){
	return 0;
}

void AsyncP2PAdv::setMinibatchPerEpoch(int mbpe){
	// TODO
}

AsyncP2PAdv::~AsyncP2PAdv() {
	// TODO Auto-generated destructor stub
}

} /* namespace dlcomm */
