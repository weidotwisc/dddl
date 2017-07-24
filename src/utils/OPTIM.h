/*
 * OPTIMSGD.h
 *
 *  Created on: Jul 21, 2017
 *      Author: weiz
 */

#ifndef SRC_UTILS_OPTIM_H_
#define SRC_UTILS_OPTIM_H_

namespace dlcomm {

/*
 *
 */
class OPTIM{
public:
	static float lr;
	static float lrd;
	static float wd;
	static float mom;
	static float damp;
	static bool nesterov;

	static void init(float _lr, float _lrd, float _wd, float _mom, float _damp, bool _nesterov);

	static void sgd(float *wPrime, float *w, float *g);

};

} /* namespace dlcomm */

#endif /* SRC_UTILS_OPTIM_H_ */
