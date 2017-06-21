/*
 * test.cpp
 *
 *  Created on: Jun 11, 2017
 *      Author: weiz
 */
#include "dlcommC.h"
#include "cuda/CudaUtils.h"
#include <assert.h>
#include <iostream>
using namespace std;


void testAllRedcue(){
	init();
	float a[10] = {1};
	for(int i = 0 ; i < 10; ++i){
		a[i] = 1;
	}
	allreduce(a, 10);
	for(int i = 0 ; i < 10; ++i){
		cout<<a[i]<<" ";
	}
	cout<<endl;
	finalize();
}

void testCC(bool onGPU){
	// step 1 initialization
		cc_init(onGPU);
		int rank = getRank();
		int worldSize = getWorldSize();
		int unit = 10000;
		int cnt = unit*(rank+1);
		float *compression = new float[cnt];
		for(int i = 0; i  < cnt; ++i){
			compression[i] = rank;
		}
		float *_compression = compression;
		if(onGPU){
			dlcomm::CudaUtils::mycudaMalloc(&_compression, sizeof(float)*cnt);
			dlcomm::CudaUtils::memcpyHost2Device(_compression, compression, sizeof(float)*cnt);
		}
		// step 2 assign cnt
		cc_assignCnt(cnt);

		// step 3 bcast cnt
		int *cnts = cc_bcastCnts();

		// step 4 assign compression
		cc_assignCompression(_compression);

		// step 5 bcast compression
		float **res = cc_bcastCompression();
		float **_res;
		if(!onGPU){
			_res = res;
		}else{
			_res = new float*[worldSize];
			for(int i = 0; i < worldSize; ++i){
				_res[i] = new float[sizeof(float)*cnts[i]];
				dlcomm::CudaUtils::memcpyDevice2Host(_res[i], res[i], cnts[i]*sizeof(float));
			}
		}
		for(int i =0; i < worldSize; ++i){
			assert(cnts[i] == (i+1)*unit);
		    	for(int j = 0; j < cnts[i]; ++j){
		      assert(_res[i][j] == i);
		      if(rank ==0){
			//		    	  	  cout<<_res[i][j]<<" ";
		      }
		    	}
			if(rank ==0){
			  //cout<<endl;
			}
		}
		
	      
		// step 6 finalize
		cc_finalize();
		if(rank == 0) std::cout<<"Test CC passed"<<endl;
		
}


int main(int argc, char **argv){
  
	testCC(true);
}



