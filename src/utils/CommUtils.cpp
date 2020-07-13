/*
 * CommUtils.cpp
 *
 *  Created on: Feb 26, 2020
 *      Author: weiz
 */

#include "CommUtils.h"
#include "../cuda/CudaUtils.h"
#include <stdio.h>
#include <stdlib.h>
#include<mpi.h>
#include <iostream>
#include<fstream>
#include <iomanip>
#include <limits>
#include <unistd.h>
namespace dlcomm {
bool CommUtils::initFlag=false;
int CommUtils::rank=0;
int CommUtils::localWorldSize=0;
int CommUtils::worldSize=0;
int CommUtils::leftNeighborRank=0;
int CommUtils::rightNeighborRank=0;
int CommUtils::neighborRank=0;
struct drand48_data CommUtils::randBuffer;
double CommUtils::randValue=0;
int *CommUtils::randpermArr=NULL;

void CommUtils::init_mpi(){
	int pr;
	if (MPI_Initialized(&pr)!=MPI_SUCCESS) {
		fprintf(stderr," Failed to execute MPI_Initialized!, Aborting ...\n");
		abort();
	}
	if (pr!=0) return;
	if (MPI_Init_thread(0, 0,MPI_THREAD_MULTIPLE,&pr)!=MPI_SUCCESS) {
		fprintf(stderr," Failed to execute MPI_Init_thread!, Aborting ...\n");
		abort();
	}
	if (pr>=MPI_THREAD_SERIALIZED) {} else {
		fprintf(stderr," ERROR: MPI_THREAD_SERIALIZED not supported\n");
		exit(8);
	}
	if (pr>=MPI_THREAD_MULTIPLE) {} else {
		fprintf(stderr," Warning: MPI_THREAD_MULTIPLE not supported\n");
	}
	printf("MPI THREAD MULTI THREAD MODE \n");
	MPI_Comm_rank(MPI_COMM_WORLD,&rank);
	MPI_Comm_size(MPI_COMM_WORLD,&worldSize);
	char *val = getenv("OMPI_COMM_WORLD_LOCAL_RANK");
	int localrank= atoi(val);
	CudaUtils::setDevice(localrank); // nb set device id
	val = getenv("OMPI_COMM_WORLD_LOCAL_SIZE");
	localWorldSize=atoi(val);
}

void CommUtils::finalize_mpi(){
	MPI_Finalize();
}

int CommUtils::getRank(){
	return rank;
}

int CommUtils::getLocalWorldSize(){
	return localWorldSize;
}

int CommUtils::getWorldSize(){
	return  worldSize;
}

void CommUtils::pickANeighbor(int rank, int worldSize, int *neighborRankPtr, int commPattern, int iters){
	init(rank, worldSize);
	switch(commPattern)
	{
		case(FIXED_COMM_PATTERN):
				pickANeighborFixed(rank, worldSize, neighborRankPtr);
				break;
		case(ALTERNATING_COMM_PATTERN):
				pickANeighborAlternating(rank, worldSize, neighborRankPtr, iters);
				break;
		case(RANDOM_COMM_PATTERN):
				pickANeighborRandom(rank, worldSize, neighborRankPtr);
				break;
		case (WORST_COMM_PATTERN):
				pickANeighborWorst(rank, worldSize, neighborRankPtr, iters);
				break;
		default:
				fprintf(stderr, "Unknown comm pattern! \n");
				exit(-1);
	}

}

void CommUtils::init(int _rank, int _worldSize){
	if(initFlag) return;
	rank = _rank;
	worldSize = _worldSize;
	rightNeighborRank = (_rank+1)%_worldSize;
	leftNeighborRank = (_rank+_worldSize-1)%_worldSize; // always assume N learners, where N%2==0 and N>=2 for syncp2padv
	neighborRank=(_rank%2 ==0)?rightNeighborRank:leftNeighborRank;
	initFlag=true;
	initRandomization();
}

void CommUtils::initRandomization(){
	srand48_r(0, &(randBuffer)); // all ranks use 0 as seed value so each iteration we will see the same rand number
	randpermArr = new int[worldSize];
	  for(int i =0 ; i < worldSize; ++i){
		  randpermArr[i] = i;
	  }
}

void CommUtils::pickANeighborFixed(int rank, int worldSize, int *neighborRankPtr){
	*neighborRankPtr = neighborRank;
}

void CommUtils::pickANeighborAlternating(int rank, int worldSize, int *neighborRankPtr, int iters){
	if(iters%2==0){
		(rank%2==0)?(*neighborRankPtr=rightNeighborRank):(*neighborRankPtr=leftNeighborRank);
	}else{
		(rank%2==0)?(*neighborRankPtr=leftNeighborRank):(*neighborRankPtr=rightNeighborRank);
	}
}

void CommUtils::pickANeighborWorst(int rank, int worldSize, int *neighborRankPtr, int iters){
	int serverID = rank / (localWorldSize);
	if(serverID%2==0){
		*neighborRankPtr=rank+localWorldSize;
	}else{
		*neighborRankPtr=rank-localWorldSize;
	}
}

void CommUtils::pickANeighborRandom(int rank, int worldSize, int *neighborRankPtr){
	// step 1 generate the random permutation, by using Fisher–Yates shuffle Algorithm
		for(int i = worldSize -1; i > 0; i--){
			drand48_r(&randBuffer, &randValue);
			int randValueScaled = randValue*(i+1); // randValueScaled is between 0 to i
			int idxToSwap = randValueScaled;
			int temp = randpermArr[i]; // swap randpermArr[i] with randpermArr[idxToSwap]
			randpermArr[i] = randpermArr[idxToSwap];
			randpermArr[idxToSwap] = temp;
		}


		// step 2 find my left neighbor and right neighbor
		for(int i =0; i < worldSize; ++i){
			if(randpermArr[i] == rank){
				if(i%2==0){
					*neighborRankPtr = randpermArr[(i+1)%worldSize];
				}else{
					*neighborRankPtr = randpermArr[(i+worldSize - 1)%worldSize];
				}
				break;
			}
		}
}

void CommUtils::collectTimers(std::vector<Timer*> & timers, const char* logFileName){
	std::ofstream logFile;
	std::string title="";
	std::vector<Timer*>::iterator it = timers.begin();
	for(it = timers.begin(); it != timers.end(); ++it){
		title += ((*it)->getName()+'\t');
	}
	if(rank == 0){
		logFile.open(logFileName);
		logFile<<title<<"\n";
	}
	for(it = timers.begin(); it != timers.end(); ++it){
		int iters = (*it)->getNumofEntries();
		double *send_data = (double *) malloc(sizeof(double)*iters);
		std::vector<double> resList = (*it)->getResList();
		int i = 0;
		for(; i < iters;++i){
			send_data[i] = resList[i];
		}
		double *recv_data = NULL;
		if(rank == 0){
			recv_data = (double*) malloc(sizeof(double)*iters*worldSize);
		}
		MPI_Gather( send_data,
		    iters,
		    MPI_DOUBLE,
		    recv_data,
		    iters,
		   MPI_DOUBLE,
		    0,
		    MPI_COMM_WORLD);
		if(rank==0){
			int i = 0, j = 0, idx=0;
			for(; i < worldSize; ++i){
				for(j=0; j < iters;++j){
					logFile<<std::fixed<<std::setprecision(5)<<recv_data[idx++]<<"\t";
				}
				logFile<<"\n";
			}
		}
		if(rank==0){
			free(recv_data);
		}
		free(send_data);

	}
	if(rank == 0){
		logFile.close();
	}

}

} /* namespace dlcomm */
