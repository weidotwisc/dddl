/*
 * CommUtils.h
 *
 *  Created on: Feb 26, 2020
 *      Author: weiz
 */

#ifndef SRC_UTILS_COMMUTILS_H_
#define SRC_UTILS_COMMUTILS_H_
#define FIXED_COMM_PATTERN 0
#define ALTERNATING_COMM_PATTERN 1
#define RANDOM_COMM_PATTERN 2
#define WORST_COMM_PATTERN 3
#include <vector>
#include <string>
#include "Timer.h"
#include<stdlib.h>
namespace dlcomm {

/*
 *
 */
class CommUtils {
public:
	static void init_mpi();
	static void finalize_mpi();
	static int getRank();
	static int getLocalWorldSize();
	static int getWorldSize();
	static void pickANeighbor(int rank, int worldSize, int *neighborRank, int commPattern, int iters);

	static void collectTimers(std::vector<Timer *> & timers, const char* logFileName);
protected:
	static bool initFlag;
	static int rank;
	static int localWorldSize;
	static int worldSize;
	static int leftNeighborRank;
	static int rightNeighborRank;
	static int neighborRank;

	static void init(int rank, int worldSize);
	/*HALF the traffic*/
	static void pickANeighborFixed(int rank, int worldSize, int *neighborRankPtr);
	static void pickANeighborAlternating(int rank, int worldSize, int *neighborRankPtr, int iters);
	static void pickANeighborRandom(int rank, int worldSize, int *neighborRankPtr);
	static void pickANeighborWorst(int rank, int worldSize, int *neighborRankPtr, int iters);

	static struct drand48_data randBuffer; // added 2019-08-12
	static double randValue; // added 2019-08-12
	static int *randpermArr;
	static void initRandomization();

};

} /* namespace dlcomm */

#endif /* SRC_UTILS_COMMUTILS_H_ */
