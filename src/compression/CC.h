/*
 * CC.h
 *
 *  Created on: Jun 20, 2017
 *      Author: weiz
 */

#ifndef SRC_COMPRESSION_CC_H_
#define SRC_COMPRESSION_CC_H_

namespace dlcomm {

/*
 * Compression and Communication
 */
class CC {
public:
	CC();
	/*one time call*/
	void init(bool onGPU);
	void finalize();
	/*end of one time call */

	/*call per minibatch */
	void assignCnt(int cnt);
	int* bcastCnts();
	void assignCompression(float *compression);
	float** bcastCompression();
	void releaseMem();
	/*call per miniBatch*/

	virtual ~CC();
private:
	int rank;
	int worldSize;
	int *cnts;
	float **res;
	bool onGPU;
};

} /* namespace dlcomm */

#endif /* SRC_COMPRESSION_CC_H_ */
