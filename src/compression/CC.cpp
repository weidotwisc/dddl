/*
 * CC.cpp
 *
 *  Created on: Jun 20, 2017
 *      Author: weiz
 */

#include "CC.h"
#include <mpi.h>
#include <string.h>
#include "cuda/CudaUtils.h"
namespace dlcomm {

CC::CC() {


}

void CC::init(){
	MPI_Init(NULL, NULL);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
	cnts = new int[worldSize];
}

void CC::assignCnt(int cnt){
	cnts[rank] = cnt;
}

void CC::assignCompression(float *compression){
	memcpy(res[rank], compression, cnts[rank]*sizeof(float));
}

int* CC::bcastCnts(){
	for(int i = 0; i < worldSize; ++i){
		MPI_Bcast(&cnts[i], 1, MPI_INT, i, MPI_COMM_WORLD);
	}
	res = new float*[worldSize];
	for(int i = 0; i < worldSize; ++i){
		res[i] = new float[cnts[i]];
		//CudaUtils::my
	}
	return cnts;
}

float **CC::bcastCompression(){
	for(int i = 0; i < worldSize; ++i){
		MPI_Bcast(res[i], cnts[i], MPI_FLOAT, i, MPI_COMM_WORLD);
	}
	return res;
}

void CC::finalize(){
	MPI_Finalize();
}

CC::~CC() {
	delete [] cnts;
}

} /* namespace dlcomm */
