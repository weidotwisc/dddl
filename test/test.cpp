/*
 * test.cpp
 *
 *  Created on: Jun 11, 2017
 *      Author: weiz
 */
#include "dlcommC.h"
#include <assert.h>
#include <iostream>
#include <string.h>
#include <stdlib.h>

#include "../src/cuda/CudaUtils.h"
using namespace std;

void test101(){
	cc_init(true);
	int rank = getRank();
	cout<<"hello world on rank "<<rank<<endl;
	cc_finalize();
}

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



void testCC(int argc, char **argv){
	assert(argc == 4);
	int unit = atoi(argv[0]);
	int iter = atoi(argv[1]);
	bool onGPU = (strcmp((argv[2]),"gpu")==0)?true:false;
	bool perf = (strcmp(argv[3], "perf")==0)?true:false;
	// step 1 initialization
		cc_init(onGPU);

		int rank = getRank();
		int worldSize = getWorldSize();
		if(onGPU){
		  dlcomm::CudaUtils::setDevice(rank);
		}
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

		for(int _i = 0; _i < iter; ++_i){
			// step 2 assign cnt
			cc_assignCnt(cnt);

			// step 3 bcast cnt
			int *cnts = cc_bcastCnts();

			// step 4 assign compression
			cc_assignCompression(_compression);

			// step 5 bcast compression
			float **res = cc_bcastCompression();
			if(!perf){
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
		    			if(onGPU){
		    				delete [] _res[i];
		    			}

				}
				if(onGPU) delete [] _res;
			} // if(!perf)
			cc_releaseMem();
			if(!perf){
			  if(rank == 0) 
			    std::cout<<"Iter" <<_i<<" PASSED"<<endl;
			}
		}// for(int _i= 0; _i <iter;++_i)
	      
		// step 7 finalize
		cc_finalize();
		

}


int main(int argc, char **argv){
	if(argc >= 2){
		if(strcmp(argv[1], "allreduce")==0){
			testAllRedcue();
		}else if(strcmp(argv[1], "CC") == 0){
			testCC(argc-2, argv+2);
		}else if(strcmp(argv[1], "101") == 0){
			test101();
		}
	}
}



