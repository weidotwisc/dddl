/*
 * TestAsyncAtom.cpp
 *
 *  Created on: Jan 24, 2018
 *      Author: weiz
 */

#include "dlcommC.h"
#include <assert.h>
#include <iostream>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>
#include "../src/cuda/CudaUtils.h"
#include "../src/utils/OPTIM.h"
using namespace std;


void initGradients(float **p, int elemNum, int rank){
	dlcomm::CudaUtils::mycudaMalloc(p, sizeof(float)*elemNum);
	float *data = (float*) malloc(sizeof(float) * elemNum);
	for(int i = 0; i < elemNum; ++i){
		data[i] = 0;
	}
	dlcomm::CudaUtils::memcpyHost2Device(*p, data, elemNum*sizeof(float));
	free(data);
}

void initWeights(float **p, int elemNum, int rank){
	dlcomm::CudaUtils::mycudaMalloc(p, sizeof(float)*elemNum);
	float *data = (float*) malloc(sizeof(float) * elemNum);
	for(int i = 0; i < elemNum; ++i){
		data[i] = rank;
	}
	dlcomm::CudaUtils::memcpyHost2Device(*p, data, elemNum*sizeof(float));
	free(data);
}

void calculateGradients(){
  //	std::cout<<"calculate gradients"<<std::endl;
  //usleep(100);
}

void applyGradients(){
  //	std::cout<<"apply gradients"<<std::endl;
}

void testAsyncAtom(){

	// step 0 Initialize mpi enviroment
	init_mt();
	int rank = getRank();
	int worldSize = getWorldSize();

	// step 1 initialize elemNum
	int elemNum = 100000;
	int mbpe = 1;
	int nEpochs = 10;
	asyncp2p_init(elemNum);
	asyncp2p_set_minibatch_per_epoch(mbpe);
	asyncp2p_set_total_epochs(nEpochs);
	// set total epochs TODO

	// step 2 initialize weights and gradients buffer
	float *weights;
	float *gradients;
	initWeights(&weights, elemNum, rank);
	initGradients(&gradients, elemNum, rank);
	asyncp2p_init_wbuf(weights);

	// step 3 main loop for training
	int i = 1;
	int preEpoch = 1;
	int cnt = 0;
	while(i <= nEpochs){
		calculateGradients();
		cnt++;
		std::cout<<"rank "<<rank<<" i"<<i<<" cnt"<<cnt<<std::endl;
		asyncp2p_pull_weights(weights);
		applyGradients();
		asyncp2p_push_weights(weights);
		//sleep(1);
		i = asyncp2p_get_epoch();
		std::cout<<"asyncp2p_get_epoch "<<i<<std::endl;
		//if(rank == 1){
		  if(i != preEpoch){
		    preEpoch = i;
		    std::cout<<"Rank"<<rank<<" finished epoch# "<<(i-1)<<" after "<<cnt<<" batches"<<std::endl;
		  }
		  //}
	
	}

	// step 4 finalize
	finalize();

	// step 5 examine what are in the weights
	if(rank == 0){
	  float *data = (float* )malloc(sizeof(float) * elemNum);
	  dlcomm::CudaUtils::memcpyDevice2Host(data, weights, sizeof(float)*elemNum);
		for(int i = 0; i < 10; ++i){
			std::cout<<data[i]<<" ";
		}
		free(data);
		std::cout<<std::endl;
	}

	
}

void testAsyncP2PAdv(){

	// step 0 Initialize mpi enviroment
	init_mt();
	int rank = getRank();
	int worldSize = getWorldSize();

	// step 1 initialize elemNum
	int elemNum = 100000;
	int mbpe = 1000;
	int nEpochs = 10;
	asyncp2padv_init(elemNum,0);
	asyncp2padv_set_minibatch_per_epoch(mbpe);
	asyncp2padv_set_total_epochs(nEpochs);
	// set total epochs TODO

	// step 2 initialize weights and gradients buffer
	float *weights;
	float *gradients;
	initWeights(&weights, elemNum, rank);
	initGradients(&gradients, elemNum, rank);
	dlcomm::OPTIM::init(elemNum);
	asyncp2padv_init_wbuf(weights);

	// step 3 main loop for training
	int i = 1;
	int preEpoch = 1;
	int cnt = 0;
	while(i <= nEpochs){
		
		cnt++;
		asyncp2padv_pull_weights(weights);
		applyGradients();
		calculateGradients();
		asyncp2padv_push_gradients(gradients);
		i = asyncp2padv_get_epoch();
		//if(rank == 1){
		  if(i != preEpoch){
		    preEpoch = i;
		    std::cout<<"Rank"<<rank<<" finished epoch# "<<(i-1)<<" after "<<cnt<<" batches"<<std::endl;
		  }
		  //}
	
	}

	// step 4 finalize
	finalize();

	// step 5 examine what are in the weights
	if(rank == 0){
	  float *data = (float* )malloc(sizeof(float) * elemNum);
	  dlcomm::CudaUtils::memcpyDevice2Host(data, weights, sizeof(float)*elemNum);
		for(int i = 0; i < 10; ++i){
			std::cout<<data[i]<<" ";
		}
		free(data);
		std::cout<<std::endl;
	}
}

/**
 * Test Asyncp2pAtom protocol
 */
int main(int argc , char **argv){
  std::cout<<"Test Asyncp2p Atom protocol"<<std::endl;
  testAsyncAtom();
  //	std::cout<<"Test Asyncp2pAdv protocol"<<std::endl;
  //	testAsyncP2PAdv();
}


