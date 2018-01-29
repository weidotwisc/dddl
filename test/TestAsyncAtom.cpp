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

#include "../src/cuda/CudaUtils.h"
using namespace std;


void initGradients(float **p, int elemNum, int rank){
	dlcomm::CudaUtils::mycudaMalloc(p, sizeof(float)*elemNum);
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
	std::cout<<"calculate gradients"<<std::endl;
}

void applyGradients(){
	std::cout<<"apply gradients"<<std::endl;
}

void simpleTest(){

	// step 0 Initialize mpi enviroment
	init_mt();
	int rank = getRank();
	int worldSize = getWorldSize();

	// step 1 initialize elemNum
	int elemNum = 100000;
	int mbpe = 1000;
	int nEpochs = 100;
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
	int i = 0;
	while(i < nEpochs){
		i = asyncp2p_get_epoch();
		calculateGradients();
		asyncp2p_pull_weights(weights);
		applyGradients();
		asyncp2p_push_weights(weights);
	}

	// step 4 finalize
	finalize();

	// step 5 examine what are in the weights
	if(rank == 0){
		for(int i = 0; i < 10; ++i){
			std::cout<<weights[i]<<" ";
		}
		std::cout<<std::endl;
	}
}

/**
 * Test Asyncp2pAtom protocol
 */
int main(int argc , char **argv){
	std::cout<<"Test Asyncp2p Atom protocol"<<std::endl;
	simpleTest();
}


