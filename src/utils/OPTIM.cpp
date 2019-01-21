/*
 * OPTIMSGD.cpp
 *
 *  Created on: Jul 21, 2017
 *      Author: weiz
 */

#include "OPTIM.h"
#include <string.h>
#include <iostream>
namespace dlcomm {
float OPTIM::lr = 0;
float OPTIM::lrd = 0;
float OPTIM::wd = 0;
float OPTIM::mom = 0;
float OPTIM::damp = 0;
bool OPTIM::nesterov = false;
size_t OPTIM::nElm = 0; // number of elements
int OPTIM::nEvals = 0; // number of updates so far
float *OPTIM::stateDfdx = 0;

void OPTIM::init(size_t _nElm){
	 nElm = _nElm;
	stateDfdx = NULL;
	nEvals = 0;
}

// write to wPrime , read from w
void OPTIM::sgd(float *__restrict__  wPrime, float *__restrict__ w, float *__restrict__ dfdx){
	// step1 apply weight decay
	if(wd!=0){
#pragma omp parallel for simd
		for(int i = 0; i < nElm; i++){
			dfdx[i] += wd*w[i];
		}
	}

	// step2 apply momentum
	if(stateDfdx == NULL){
		stateDfdx = (float *) malloc(sizeof(float)*nElm);
		memcpy(stateDfdx, dfdx, sizeof(float)*nElm);
	}else{
#pragma omp parallel for simd
		for(int i = 0; i < nElm; i++){
			stateDfdx[i] *= mom;
			stateDfdx[i] += (1-damp)*dfdx[i];
		}

		if(nesterov){
#pragma omp parallel for simd
			for(int i = 0; i < nElm; ++i){
				dfdx[i] += mom*stateDfdx[i];
			}
		}else{
			dfdx = stateDfdx;
		}
	}

	// step3 learning rate decay
	float clr = lr / (1+nEvals*lrd);
	nEvals++;

	// step4 apply update
	#pragma omp parallel for simd
	for(int i =0; i < nElm; ++i){
	  //std::cout<<"w'"<<wPrime[i]<<", w"<<w[i]<<",clr"<<clr<<",dfdx"<<dfdx[i]<<std::endl;
		wPrime[i] = w[i] - clr*dfdx[i];
	}
}

} /* namespace dlcomm */
