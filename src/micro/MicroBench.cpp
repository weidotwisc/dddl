/*
 * MicroBench.cpp
 *
 *  Created on: Feb 24, 2020
 *      Author: weiz
 */

#include "MicroBench.h"

namespace dlcomm {

MicroBench::MicroBench() :nbytes(0), rank(0), worldSize(0){
	// TODO Auto-generated constructor stub

}

MicroBench::MicroBench(int rank, int worldSize, int nbytes): rank(rank), worldSize(worldSize), nbytes(nbytes), nElems(nbytes/4){

}

MicroBench::~MicroBench() {
	// TODO Auto-generated destructor stub
}

} /* namespace dlcomm */
