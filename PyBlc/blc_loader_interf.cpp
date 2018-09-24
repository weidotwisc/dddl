

#include "blc_ImageLoader.hpp"

extern "C" { 

#include "blc_loader_interf.h"

/******************************************************************************/
uint64_t  
blcldr_Init(uint64_t cap,const char *filelist, 
	     uint64_t augmode, uint64_t width, uint64_t height,
	     uint64_t lblsz, uint64_t Nthr, uint64_t batchsize, 
	     uint64_t rank, uint64_t Nranks) {
  blc_ImageLoader *pIL = new blc_ImageLoader(cap,                                // buffer capacity per thread
					     filelist,                           // files to operate on
					     augmode,                            // what data augmentations
					     width,height,lblsz,
					     Nthr,                               // how many threads in a rank
					     batchsize,                          // batchsize
					     rank,Nranks);
  uint64_t hdl = (uint64_t)pIL;
  return hdl;
}

/******************************************************************************/
/* ibufs: Nthr*(cap+2) addrs to buffers for bsz*width*hght*3 float32          */
/* lbufs Nthr*(cap+2) addrs to buffers for lblsz float32                      */
/******************************************************************************/
uint64_t  
blcldr_InitWithBufs(uint64_t *ibufs, uint64_t *lbufs,
		    uint64_t cap,const char *filelist, 
		    uint64_t augmode, uint64_t width, uint64_t height,
		    uint64_t lblsz, uint64_t Nthr, uint64_t batchsize, 
		    uint64_t rank, uint64_t Nranks) {
  blc_ImageLoader *pIL = new blc_ImageLoader(ibufs,lbufs,                        // preallocated buffers to use, 64bit addrs
					     cap,                                // buffer capacity per thread
					     filelist,                           // files to operate on
					     augmode,                            // what data augmentations
					     width,height,lblsz,
					     Nthr,                               // how many threads in a rank
					     batchsize,                          // batchsize
					     rank,Nranks);
  uint64_t hdl = (uint64_t)pIL;
  return hdl;
}


void      
blcldr_Finalize(uint64_t handle) {
  blc_ImageLoader *pIL = (blc_ImageLoader *)handle;
  pIL->Terminate();
  delete pIL;
}


blcldr_batch *
blcldr_NextBatch(uint64_t handle) { 
  blc_ImageLoader *pIL = (blc_ImageLoader *)handle;
  blcldr_batch *pB =(blcldr_batch*)pIL->Get();
  return pB;
}


uint32_t
blcldr_NextBatchWithBufs(uint64_t handle) { 
  blc_ImageLoader *pIL = (blc_ImageLoader *)handle;
  uint32_t index =pIL->GetWithBufs();
  return index;
}

}
