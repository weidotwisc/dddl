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
	void init(bool onGPU);

	void assignCnt(int cnt);
	int* bcastCnts();
	void assignCompression(float *compression);
	float** bcastCompression();
	void finalize();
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
