/*
 * dlcommC.cpp
 *
 *  Created on: Jun 14, 2017
 *      Author: weiz
 */

#include "dlcommC.h"
#include "asyncp2p/AsyncP2P.h"
#include "asyncp2patom/AsyncP2PAtom.h"
#include "asyncp2patomsuper/AsyncP2PAtomSuper.h"
#include "asyncp2patomsuperrand/AsyncP2PAtomSuperRand.h"
#include "asyncp2patomrand/AsyncP2PAtomRand.h"
#include "asyncp2padv/AsyncP2PAdv.h"
#include "chord/Chord.h"
#include "compression/CC.h"
#include "syncp2p/SyncP2P.h"
#include "syncp2padv/SyncP2PAdv.h"
#include "syncp2padvrand/SyncP2PAdvRand.h"
#include "syncp2padvhalf/SyncP2PAdvHalf.h"
#include "syncp2padvhalfrand/SyncP2PAdvHalfRand.h"
#include "utils/OPTIM.h"
#include "cuda/CudaUtils.h"
#include <iostream>
#include <mpi.h>
#include <stdlib.h>
#include <assert.h>
#include <stdlib.h>
#include <string.h>
#ifdef __cplusplus
extern "C" {
#endif

//////////////////
// COMMON UTILS //
//////////////////

void init() { MPI_Init(NULL, NULL); }

void init_mt() {
  int provided, claimed;
  MPI_Init_thread(0, 0, MPI_THREAD_MULTIPLE,
                  &provided); // just ask for  MPI_THREAD_MULTIPLE for now
  if (provided < MPI_THREAD_MULTIPLE) {
    std::cerr << " the provided level MPI thread support is " << provided
              << std::endl;
    exit(1);
  }
  // std::cout << "MPI thread support is at level " << provided << std::endl;
}

int getRank() {
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

int getWorldSize() {
  int world_size;
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  return world_size;
}

void finalize() { MPI_Finalize(); }

///////////////
// ALLREDUCE //
///////////////

void bcast(float *buffer, int count) {
  MPI_Bcast(buffer, count, MPI_FLOAT, 0, MPI_COMM_WORLD);
}

void allreduce(float *buf, int count) {
  MPI_Allreduce(MPI_IN_PLACE, buf, count, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
}

void allreduce_max(float *buf, int count) {
  MPI_Allreduce(MPI_IN_PLACE, (int*) buf, count, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
}

/////////////////
// SYNC D-PSGD //
/////////////////
dlcomm::SyncP2P *syncP2P;
int syncp2p_init_flag = 0;
void syncp2p_init(int elemenNum) {
  int rank = getRank();
  int worldSize = getWorldSize();
  syncP2P = new dlcomm::SyncP2P(rank, worldSize, elemenNum);
}
void syncp2p_push_pull_weights(float *weights) {
  syncP2P->pushAndPullWeights(weights);
}
void syncp2p_blc_push_pull_weights(float *weights, int elemNum){
	if(syncp2p_init_flag == 0){
		syncp2p_init_flag = 1;
		syncp2p_init(elemNum);
	}
	syncp2p_push_pull_weights(weights);
}

///////////////////////////////////////////////////
// SYNC D-PSGD COMMUNICATION/COMPUTATION OVERLAP //
///////////////////////////////////////////////////


dlcomm::SyncP2PAdv *syncP2PAdv;
int syncp2padv_init_flag = 0;
void syncp2padv_init(int elemenNum) {
  int rank = getRank();
  int worldSize = getWorldSize();
  char *randVal = getenv("DLCOMM_RAND");
  char *halfVal =  getenv("DLCOMM_HALF");
  if(halfVal != NULL && strcmp(halfVal, "TRUE")==0){ // added 2019-09-25, weiz, simulate only communicate with one side neighbors
	  if(randVal != NULL && strcmp(randVal, "TRUE")==0){
		  syncP2PAdv = new dlcomm::SyncP2PAdvHalfRand(rank, worldSize, elemenNum);
		  printf("syncp2padvhalfrand is generated\n");
	  }else{
		  syncP2PAdv = new dlcomm::SyncP2PAdvHalf(rank, worldSize, elemenNum);
		  printf("syncp2padvhalf is generated\n");
	  }
	  syncp2padv_scaling_factor = 2.0f; // 2019-09-25 weiz, we only need to divide by two in this case
  }else{
	  if(randVal!=NULL && strcmp(randVal, "TRUE") == 0){
		  syncP2PAdv = new dlcomm::SyncP2PAdvRand(rank, worldSize, elemenNum);
		  printf("syncp2padvrand is generated\n");
	  }else{
		  syncP2PAdv = new dlcomm::SyncP2PAdv(rank, worldSize, elemenNum);
		  printf("syncp2padv is generated\n");
	  }
	  syncp2padv_scaling_factor = 3.0f; // 2019-09-25, weiz
  }
}
void syncp2padv_pull_weights(float *weights) {
  syncP2PAdv->pullWeights(weights);
}
void syncp2padv_push_weights(float *weights) {
  syncP2PAdv->pushWeights(weights);
}


void syncp2padv_blc_pull_weights(float *weights, int elemNum){
	/*the first call will be a pull call*/
	if(syncp2padv_init_flag ==0){
		syncp2padv_init(elemNum);
		syncp2padv_init_flag = 1;
		return; // Wei: 2018-09-27, the first pull weights is a dummy call, 2019-01-10, note previously (as in icml'18, the order is push_weights, cal, pull_weights, we make this dummy call, so that syncp2padv is similarly structured called as other protocols, i.e., pullweights cal pushweights
	}
	syncp2padv_pull_weights(weights);
}
void syncp2padv_blc_push_weights(float *weights, int elemNum){

	syncp2padv_push_weights(weights);
}

//////////////////
// ASYNC D-PSGD //
//////////////////
dlcomm::AsyncP2PAtom *asyncP2P;

int asyncp2p_total_epochs=0; // 2019-02-01 temporary variables, hold the variables values and use them for the latent initialization calls
int asyncp2p_mbpe=0;
void asyncp2p_init(int elemenNum) {
  int rank = getRank();
  int worldSize = getWorldSize();
  char *val = getenv("DLCOMM_RAND");
  if(val!=NULL && strcmp(val, "TRUE") == 0){
	  asyncP2P = new dlcomm::AsyncP2PAtomRand(rank, worldSize, elemenNum);
	  printf("asyncp2patomrand is generated \n");
    }else{
    		asyncP2P = new dlcomm::AsyncP2PAtom(rank, worldSize, elemenNum);
    		printf("asyncp2patom is generated \n");
    }



}

void asyncp2p_init_wbuf(float *wBufOnDevice) {
  asyncP2P->initWBuf(wBufOnDevice);
}
void asyncp2p_push_weights(float *weights) { asyncP2P->pushWeights(weights); }
void asyncp2p_pull_weights(float *weights) { asyncP2P->pullWeights(weights); }
int asyncp2p_get_epoch(){return asyncP2P->getEpoch();}
void asyncp2p_set_minibatch_per_epoch(int mbpe){asyncP2P->setMinibatchPerEpoch(mbpe);}
void  asyncp2p_set_total_epochs(int _t){asyncP2P->set_total_epochs(_t);}

void asyncp2p_blc_set_minibatch_per_epoch(int mbpe){
	asyncp2p_mbpe = mbpe;
}
void asyncp2p_blc_set_total_epochs(int _t){
	asyncp2p_total_epochs = _t;
}

int asyncp2p_init_flag = 0;
void asyncp2p_blc_pull_weights(float *weights, int elemNum){
	if(asyncp2p_init_flag == 0){
		asyncp2p_init(elemNum);
		asyncp2p_set_minibatch_per_epoch(asyncp2p_mbpe);
		asyncp2p_set_total_epochs(asyncp2p_total_epochs);
		asyncp2p_init_wbuf(weights);
		asyncp2p_init_flag = 1;
	}
	asyncp2p_pull_weights(weights);
}
void asyncp2p_blc_push_weights(float *weights, int elemNum){
	asyncp2p_push_weights(weights);
}
int asyncp2p_blc_get_epoch(){
	return asyncp2p_get_epoch();
}

int asyncp2p_blc_get_mbs(){
	if(asyncp2p_init_flag == 0){
		return 0;
	}else{
		return asyncP2P->getMBs();
	}
}

//////////////////
// ASYNC SUPER D-PSGD //
//////////////////
dlcomm::AsyncP2PAtomSuper *asyncP2PSuper;
int asyncp2psuper_total_epochs=0; // 2019-03-17 temporary variables, hold the variables values and use them for the latent initialization calls
int asyncp2psuper_mbpe=0;
void asyncp2psuper_init(int elemenNum, int groupSize) { // device id is set up in the app world, so we don't need the gpus per server info, we can get
	// also get gpus per server from OMPI_COMM_WORLD_LOCAL_SIZE  env var
  int rank = getRank();
  int worldSize = getWorldSize();
  char *val = getenv("DLCOMM_RAND");
  if(val!=NULL && strcmp(val, "TRUE") == 0){
	  asyncP2PSuper = new dlcomm::AsyncP2PAtomSuperRand(rank, worldSize, elemenNum, groupSize);
	  printf("asyncp2patomsuperrand is generated \n");
  }else{
	  asyncP2PSuper = new dlcomm::AsyncP2PAtomSuper(rank, worldSize, elemenNum, groupSize);
	  printf("asyncp2patomsuper is generated \n");
  }

}

void asyncp2psuper_init_wbuf(float *wBufOnDevice) {
  asyncP2PSuper->initWBuf(wBufOnDevice);
}
void asyncp2psuper_push_weights(float *weights) { asyncP2PSuper->pushWeights(weights); }
void asyncp2psuper_pull_weights(float *weights) { asyncP2PSuper->pullWeights(weights); }
int asyncp2psuper_get_epoch(){return asyncP2PSuper->getEpoch();}
void asyncp2psuper_set_minibatch_per_epoch(int mbpe){asyncP2PSuper->setMinibatchPerEpoch(mbpe);}
void  asyncp2psuper_set_total_epochs(int _t){asyncP2PSuper->set_total_epochs(_t);}

void asyncp2psuper_blc_set_minibatch_per_epoch(int mbpe){
	asyncp2psuper_mbpe = mbpe;
}
void asyncp2psuper_blc_set_total_epochs(int _t){
	asyncp2psuper_total_epochs = _t;
}

int asyncp2psuper_init_flag = 0;
void asyncp2psuper_blc_pull_weights(float *weights, int elemNum, int groupSize){
	if(asyncp2psuper_init_flag == 0){
		asyncp2psuper_init(elemNum, groupSize);
		asyncp2psuper_set_minibatch_per_epoch(asyncp2psuper_mbpe);
		asyncp2psuper_set_total_epochs(asyncp2psuper_total_epochs);
		int rank = getRank();
		if(rank % groupSize == 0){ // further note by weiz 2019-10-05, only super learner is going to call init_wbuf, which will call
			// the open threads, create send/recv buffers stuff
			asyncp2psuper_init_wbuf(weights); // 2019-03-17 only super learners set up weights buffer on cpu and start global counter logging comm
		}
		asyncp2psuper_init_flag = 1;
	}
	asyncp2psuper_pull_weights(weights);
}
void asyncp2psuper_blc_push_weights(float *weights, int elemNum){
	asyncp2psuper_push_weights(weights);
}
int asyncp2psuper_blc_get_epoch(){
	return asyncp2psuper_get_epoch();
}

int asyncp2psuper_blc_get_mbs(){
	if(asyncp2psuper_init_flag == 0){
		return 0;
	}else{
		return asyncP2PSuper->getMBs();
	}
}

///////////////
// Utils function print a pytorch tensor added 2018-11-27
//assuming data_ptr is always on GPU
//////////////
void p2p_blc_print_tensor(float* data_ptr, int numel){
	int sz = sizeof(float) * numel;
	float *dst = (float*) malloc(sz);
	dlcomm::CudaUtils::memcpyDevice2Host(dst, (const void*) data_ptr, sz);
	int i =0;
	for(; i < numel; ++i){
		printf("%f ",dst[i]);
	}
	printf("\n");
}

//////////////////
// ASYNC D-PSGD decentralized  adv//
//////////////////
dlcomm::AsyncP2PAdv *asyncP2PAdv;
dlcomm::Chord *chord = NULL;
bool isChord = false;
int asyncp2padv_total_epochs=0; // 2019-01-10 temporary variables, hold the variables values and use them for the latent initialization calls
int asyncp2padv_mbpe=0;
int asyncp2padv_extraLines=0;
void asyncp2padv_blc_init_cpu_optimizer(float lr, float wd, float mom, float lrd, float damp, int nesterov, int elemNum){
	optim_sgd_set_lr(lr);
	optim_sgd_set_wd(wd);
	optim_sgd_set_mom(mom);
	optim_sgd_set_lrd(lrd);
	optim_sgd_set_damp(damp);
	optim_sgd_set_nesterov(nesterov);
	optim_sgd_init(elemNum);
}
void asyncp2padv_init(int elemenNum, int extraLines) {
  int rank = getRank();
  int worldSize = getWorldSize();
  if(extraLines == -1){
	  isChord = true;
  }
  if(isChord){
	  chord = new dlcomm::Chord(rank, worldSize, elemenNum);
  }else{
	  asyncP2PAdv = new dlcomm::AsyncP2PAdv(rank, worldSize, elemenNum, extraLines);
  }
}

void asyncp2padv_init_wbuf(float *wBufOnDevice) {
	if(isChord){
		chord->initWBuf(wBufOnDevice);
	}else{
		asyncP2PAdv->initWBuf(wBufOnDevice);
	}
}
void asyncp2padv_push_gradients(float *gradients) {
	if(isChord){
		chord->pushGradients(gradients);
	}else{
		asyncP2PAdv->pushGradients(gradients);
	}

}
void asyncp2padv_pull_weights(float *weights) {
	if(isChord){
		chord->pullWeights(weights);
	}else{
		asyncP2PAdv->pullWeights(weights);
	}
}
int asyncp2padv_get_epoch(){
	if(isChord){
		return chord->getEpoch();
	}else{
		return asyncP2PAdv->getEpoch();
	}
}
void asyncp2padv_set_minibatch_per_epoch(int mbpe){
	if(isChord){
		chord->setMinibatchPerEpoch(mbpe);
	}else{
		asyncP2PAdv->setMinibatchPerEpoch(mbpe);
	}
}
 void  asyncp2padv_set_total_epochs(int _t){
	 if(isChord){
		 chord->set_total_epochs(_t);
	 }else{
		 asyncP2PAdv->set_total_epochs(_t);
	 }
 }

 int asyncp2padv_init_flag=0;
 void asyncp2padv_blc_pull_weights(float *weights, int elemNum){
	 if(asyncp2padv_init_flag == 0){
	 		asyncp2padv_init(elemNum,asyncp2padv_extraLines);
	 		assert(asyncp2padv_mbpe!=0 && asyncp2padv_total_epochs!=0);
	 		asyncp2padv_set_minibatch_per_epoch(asyncp2padv_mbpe);
	 		asyncp2padv_set_total_epochs(asyncp2padv_total_epochs);
	 		asyncp2padv_init_wbuf(weights);
	 		asyncp2padv_init_flag = 1;
	 	}
	 	asyncp2padv_pull_weights(weights);

 }
 void asyncp2padv_blc_push_gradients(float *gradients, int elemNum){
	 asyncp2padv_push_gradients(gradients); // to make APIs consistent, i keep elemNum here, although it is a redundant value
 }

 int asyncp2padv_blc_get_epoch(){
	 return asyncp2padv_get_epoch();
 }
 void asyncp2padv_blc_set_minibatch_per_epoch(int mbpe){
	 asyncp2padv_mbpe = mbpe;
	 //asyncp2padv_set_minibatch_per_epoch(mbpe);
 }
 void asyncp2padv_blc_set_total_epochs(int _t){
	 asyncp2padv_total_epochs = _t;
	 //asyncp2padv_set_total_epochs(_t);
 }

 // 2019-01-10, this apis enable all the following pullWeights api only needs to pass the weights buf pointer, and the size of the weights
 void asyncp2padv_blc_set_extralines(int _extraLines){
	 asyncp2padv_extraLines = _extraLines;
 }

/////////////////
// COMPRESSION //
/////////////////
dlcomm::CC *cc;
void cc_init(bool onGPU) {
  cc = new dlcomm::CC();
  cc->init(onGPU);
}
void cc_assignCnt(int cnt) { cc->assignCnt(cnt); }
int *cc_bcastCnts() { return cc->bcastCnts(); }
void cc_assignCompression(float *compression) {
  cc->assignCompression(compression);
}
float **cc_bcastCompression() { return cc->bcastCompression(); }
void cc_releaseMem() { cc->releaseMem(); }
void cc_finalize() { cc->finalize(); }

/************/
/*optim.sgd*/
/************/
void optim_sgd_set_lr(float lr){
	dlcomm::OPTIM::lr = lr;
}
void optim_sgd_set_lrd(float lrd){
	dlcomm::OPTIM::lrd = lrd;
}
void optim_sgd_set_wd(float wd){
	dlcomm::OPTIM::wd = wd;
}
void optim_sgd_set_mom(float mom){
	dlcomm::OPTIM::mom = mom;
}
void optim_sgd_set_damp(float damp){
	dlcomm::OPTIM::damp = damp;
}
void optim_sgd_set_nesterov(bool nesterov){
	dlcomm::OPTIM::nesterov = nesterov;
}
void optim_sgd_init(size_t elem){
	dlcomm::OPTIM::init(elem);
}

void optim_sgd_print(){
	printf("elem:%d, lr:%f, lrd:%f, wd:%f, mom:%f, damp:%f, nesterov:%d\n",
	       dlcomm::OPTIM::nElm,
			dlcomm::OPTIM::lr,
			dlcomm::OPTIM::lrd,
			dlcomm::OPTIM::wd,
			dlcomm::OPTIM::mom,
			dlcomm::OPTIM::damp,
			dlcomm::OPTIM::nesterov);
}

  void optim_sgd(float *w, float *dfdx){
    dlcomm::OPTIM::sgd(w, w, dfdx);
  }


#ifdef __cplusplus
}
#endif
