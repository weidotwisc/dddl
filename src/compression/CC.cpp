/*
 * CC.cpp
 *
 *  Created on: Jun 20, 2017
 *      Author: weiz
 */

#include "CC.h"
#include <mpi.h>
#include <string.h>
#include <iostream>

#include "../cuda/CudaUtils.h"
namespace dlcomm {

CC::CC() {
	onGPU = false;
}

void CC::init(bool  onGPU){
	this->onGPU = onGPU;
	//MPI_Init(NULL, NULL);
	int provided, claimed;
	MPI_Init_thread(0, 0, MPI_THREAD_MULTIPLE,
                  &provided); // just ask for  MPI_THREAD_MULTIPLE for now
	if (provided < MPI_THREAD_MULTIPLE) {
	  std::cerr << " the provided level MPI thread support is " << provided
		    << std::endl;
	  exit(1);
	}
  
	//	std::cout << "MPI thread support is at level " << provided << std::endl;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
	cnts = new int[worldSize];
	res = new float*[worldSize];
}

void CC::assignCnt(int cnt){
	cnts[rank] = cnt;
}

void CC::assignCompression(float *compression){
	if(!onGPU){
		memcpy(res[rank], compression, cnts[rank]*sizeof(float));
	}else{// onGPU
		CudaUtils::cudaMemcpyDevice2Device(res[rank], compression, cnts[rank]*sizeof(float));
	}
}

int* CC::bcastCnts(){
	for(int i = 0; i < worldSize; ++i){
		MPI_Bcast(&cnts[i], 1, MPI_INT, i, MPI_COMM_WORLD);
	}

	for(int i = 0; i < worldSize; ++i){
		if(!onGPU){
			res[i] = new float[cnts[i]];
		}else{
			CudaUtils::mycudaMalloc(&(res[i]), cnts[i]*sizeof(float));
		}

	}
	return cnts;
}

float **CC::bcastCompression(){
	for(int i = 0; i < worldSize; ++i){
		MPI_Bcast(res[i], cnts[i], MPI_FLOAT, i, MPI_COMM_WORLD);
	}
	return res;
}

void CC::releaseMem(){
	if(!onGPU){
		for(int i = 0; i < worldSize; ++i){
			delete [] res[i];
		}
	}else{
		for(int i = 0; i < worldSize; ++i){
			dlcomm::CudaUtils::mycudaFree(res[i]);
		}
	}
}
void CC::finalize(){
	MPI_Finalize();
}

CC::~CC() {
	delete [] cnts;
	delete [] res;
}

} /* namespace dlcomm */
