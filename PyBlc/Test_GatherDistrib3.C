

#include <string.h>
#include <stdio.h>
#include <sys/time.h>
#include <unistd.h>

#include <cuda_runtime_api.h>
#include <cuda.h>
#include <cublas_v2.h>

extern "C" {
#include "blc_sync_interf.h"
}

#define W_SIZE 1000000
#define NW 100


uint64_t GetTimeStamp() {
    struct timeval tv;
    gettimeofday(&tv,NULL);
    return tv.tv_sec*(uint64_t)1000000+tv.tv_usec;
}


float *CreateHostBuf(int numfloats) { 
  float *pB;
  cudaError_t cuerr = cudaMallocHost((void**)&pB,numfloats*sizeof(float));
    if (cudaSuccess!=cuerr) {
      fprintf(stderr," cudamallochost failed %ld!\n",cuerr);
      abort();
    }
  return pB;
}


float *CreateDeviceBuf(int numfloats) { 
  float *pB;
  cudaError_t cuerr = cudaMalloc((void**)&pB,numfloats*sizeof(float));
    if (cudaSuccess!=cuerr) {
      fprintf(stderr," cudamallochost failed %ld!\n",cuerr);
      abort();
    }
  return pB;
}




int main(int argc, char **argv) { 



   float *Ws[NW];
   float *pB = CreateDeviceBuf(NW*W_SIZE);
   float *pBH = CreateHostBuf(NW*W_SIZE);
   for (int k=0; k<NW*W_SIZE;k++)
     pBH[k] = k;

   fprintf(stderr," %f %f %f \n",pBH[1],pBH[NW*W_SIZE/2],pBH[NW*W_SIZE-1]);
   cudaMemcpy(pB,pBH,NW*W_SIZE*sizeof(float),cudaMemcpyDefault);

   for (int k=0; k<NW; k++) {
     Ws[k] = CreateDeviceBuf(W_SIZE);
   }

   uint64_t cvec[NW*2];
   for (int k=0; k<2*NW; k+=2) {
     cvec[k]=W_SIZE*sizeof(float);
     cvec[k+1] = (uint64_t)Ws[k/2];
   }

   blcsnc_FloatDistribGPUTensors(pB,cvec,NW*2,1.0);
   for (int k=0; k<10; k++) { 
     uint64_t t1 = GetTimeStamp();
     blcsnc_FloatGatherGPUTensors(pB,cvec,NW*2);
     blcsnc_FloatDistribGPUTensors(pB,cvec,NW*2,1.1);
     uint64_t t2 = GetTimeStamp();
     fprintf(stderr,"time %lu - %lu = %lu \n",t2,t1,t2-t1);
   }
   blcsnc_FloatGatherGPUTensors(pB,cvec,NW*2);
   cudaMemcpy(pBH,pB,NW*W_SIZE*sizeof(float),cudaMemcpyDefault);

   fprintf(stderr," %f %f %f \n",pBH[1],pBH[NW*W_SIZE/2],pBH[NW*W_SIZE-1]);
   return 0;
}
