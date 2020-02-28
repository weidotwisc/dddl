/*
 * CommUtils.cpp
 *
 *  Created on: Feb 26, 2020
 *      Author: weiz
 */

#include "CommUtils.h"
#include <stdio.h>
#include <stdlib.h>
namespace dlcomm {
bool CommUtils::initFlag=false;
long CommUtils::iters=0;
int CommUtils::rank=0;
int CommUtils::worldSize=0;
int CommUtils::leftNeighborRank=0;
int CommUtils::rightNeighborRank=0;
int CommUtils::neighborRank=0;
void CommUtils::pickANeighbor(int rank, int worldSize, int *neighborRank, int commPattern){
	init(rank, worldSize);
	switch(commPattern)
	{
		case(FIXED_COMM_PATTERN):
				pickANeighborFixed(rank, worldSize, neighborRank);
				break;
		case(ALTERNATING_COMM_PATTERN):
				pickANeighborAlternating(rank, worldSize, neighborRank);
				break;
		case(RANDOM_COMM_PATTERN):
				pickANeighborRandom(rank, worldSize, neighborRank);
				break;
		default:
				fprintf(stderr, "Unknown comm pattern! \n");
				exit(-1);
	}
	iters++;
}

void CommUtils::init(int _rank, int _worldSize){
	if(initFlag) return;
	rank = _rank;
	worldSize = _worldSize;
	rightNeighborRank = (_rank+1)%_worldSize;
	leftNeighborRank = (_rank+_worldSize-1)%_worldSize; // always assume N learners, where N%2==0 and N>=2 for syncp2padv
	neighborRank=(_rank%2 ==0)?rightNeighborRank:leftNeighborRank;
	initFlag=true;
}

void CommUtils::pickANeighborFixed(int rank, int worldSize, int *neighborRankPtr){
	*neighborRankPtr = neighborRank;
}

void CommUtils::pickANeighborAlternating(int rank, int worldSize, int *neighborRankPtr){
	if(iters%2==0){
		(rank%2==0)?(*neighborRankPtr=rightNeighborRank):(*neighborRankPtr=leftNeighborRank);
	}else{
		(rank%2==0)?(*neighborRankPtr=leftNeighborRank):(*neighborRankPtr=rightNeighborRank);
	}
}

void CommUtils::pickANeighborRandom(int rank, int worldSize, int *neighborRankPtr){
	fprintf(stderr, "Not implemented yet! \n");
	exit(-1);
}

} /* namespace dlcomm */
