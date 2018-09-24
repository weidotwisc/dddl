

#include <stdint.h>

uint64_t  blcldr_Init(uint64_t cap,const char *filelist, 
		       uint64_t augmode, uint64_t width, uint64_t height,
		       uint64_t lblsz, uint64_t Nthr, uint64_t batchsize, 
		       uint64_t rank, uint64_t Nranks);
uint64_t  blcldr_InitWithBufs(uint64_t *ibufs, uint64_t *lbufs,
			      uint64_t cap,const char *filelist, 
			      uint64_t augmode, uint64_t width, uint64_t height,
			      uint64_t lblsz, uint64_t Nthr, uint64_t batchsize, 
			      uint64_t rank, uint64_t Nranks);
void      blcldr_Finalize(uint64_t handle);

////////////////////////////////////////////////////////////////////////////////
// A batch is one consecutive chunk of memory, we 'overlay' the header. 
// At the beginning there are batchsize, hight, width and number of channels. 
// After these 16 bytes come 'bsz*sizeof(uint32_t)' bytes with labels, 
// followed by bsz*hght*wdth*chnls*sizeof(float) pixel values
////////////////////////////////////////////////////////////////////////////////
typedef struct {
  uint32_t bsz, hght,wdth,chnls, lblsz;
  char buf[1];
} blcldr_batch;

blcldr_batch *blcldr_NextBatch(uint64_t handle);
uint32_t blcldr_NextBatchWithBufs(uint64_t handle);

uint32_t *blcldr_AccessLabels(blcldr_batch *pB) { 
  uint32_t *pL = (uint32_t*)pB->buf;
  return pL;
}

float *blcldr_AccessImgs(blcldr_batch *pB) { 
  uint32_t *pL = (uint32_t*)pB->buf;
  pL = pL + pB->bsz*pB->lblsz;                                                             // increments in units of 4 bytes!
  return (float*)pL;
}

