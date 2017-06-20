/*
 * test.cpp
 *
 *  Created on: Jun 11, 2017
 *      Author: weiz
 */
#include "dlcommC.h"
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

void testCC(){
	// step 1 initialization
		cc_init();
		int rank = getRank();
		int worldSize = getWorldSize();
		int cnt = 10*rank;
		float *compression = new float[cnt];
		for(int i = 0; i  < cnt; ++i){
			compression[i] = rank;
		}
		// step 2 assign cnt
		cc_assignCnt(cnt);

		// step 3 bcast cnt
		int *cnts = cc_bcastCnts();

		// step 4 assign compression
		cc_assignCompression(compression);

		// step 5 bcast compression
		float **res = cc_bcastCompression();
		for(int i =0; i < worldSize; ++i){
			for(int j = 0; j < cnts[i]; ++j){
				cout<<res[i][j]<<" ";
			}
			cout<<endl;
		}
		// step 6 finalize
		cc_finalize();
}


int main(int argc, char **argv){
	testCC();
}



