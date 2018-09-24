

#include <string.h>
#include <stdio.h>

#include <cuda_runtime_api.h>
#include <cuda.h>
#include <cublas_v2.h>

#include <sys/time.h>
#include <unistd.h>

uint64_t GetTimeStamp() {
    struct timeval tv;
    gettimeofday(&tv,NULL);
    return tv.tv_sec*(uint64_t)1000000+tv.tv_usec;
}



#define W_SIZE 1000000   // 4 MB of floating point numbers
#define NW 100           // 100 buffers with weights/gradients
#define NS 100            // how many streams to split over
cudaStream_t CuStrms[NS];
cublasHandle_t blcsnc_cubh;


void CreateStrms(cudaStream_t *S, int N) {
  for (int k=0; k<N; k++) {
    cudaError_t cuerr = cudaStreamCreate(&(S[k]));
    if ( cudaSuccess!=cuerr ) {
      fprintf(stderr," Failed to create cuda stream %d\n",cuerr);
      abort();
    }
  }
}


void SyncStrms(cudaStream_t *S, int N) {
  for (int k=0; k<N; k++) {
    cudaError_t cuerr = cudaStreamSynchronize(S[k]);
    if (cudaSuccess!=cuerr) {
      fprintf(stderr," cudastreamsync failed %ld!\n",cuerr);
      abort();
    }
  }
}


int CuInit=0;
void DoCuInit(void) {
  CuInit=1;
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


  
void FloatGatherGPUTensors(float *pBuf, uint64_t *cvec,long L) {
  long j;
  long offset=0;
  if (!CuInit)    DoCuInit();
  for (j=0;j<L;j+=2) {
    cudaMemcpyAsync(pBuf+offset,(void*)cvec[j+1],cvec[j],cudaMemcpyDeviceToDevice,CuStrms[j%NS]);
    // cudaMemcpy(pBuf+offset,(void*)cvec[j+1],cvec[j],cudaMemcpyDefault);
    offset+=(cvec[j]/sizeof(float));
  }
}    

void FloatDistribGPUTensors(float *pBuf, uint64_t *cvec,long L, float scale) {
  long j;
  long offset=0;
  if (!CuInit)    DoCuInit();
  for (j=0;j<L;j+=2) {
    cudaMemcpyAsync((void*)cvec[j+1],pBuf+offset,cvec[j],cudaMemcpyDeviceToDevice,CuStrms[j%NS]);
    // cudaMemcpy((void*)cvec[j+1],pBuf+offset,cvec[j],cudaMemcpyDefault);
    long Nfl = (cvec[j]/sizeof(float));
    offset+=Nfl;
  }
}    




int main(int argc, char **argv) { 
  CreateStrms(CuStrms,NS);
  SyncStrms(CuStrms,NS);
  if ( cublasCreate(&blcsnc_cubh) != CUBLAS_STATUS_SUCCESS) {
    fprintf (stderr,"CUBLAS initialization failed\n");
    abort();
  }
  else fprintf(stderr,"blcsnc cublas handle created \n");
  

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

   FloatDistribGPUTensors(pB,cvec,NW*2,1.0);
   SyncStrms(CuStrms,NS);
   float scale=1.1;
   fprintf(stderr," %f %f %f \n",pBH[1],pBH[NW*W_SIZE/2],pBH[NW*W_SIZE-1]);

   for (int j=0; j<10; j++) { 
     uint64_t t1 = GetTimeStamp();
     FloatGatherGPUTensors(pB,cvec,NW*2);
     SyncStrms(CuStrms,NS);
     cublasSscal(blcsnc_cubh,NW*W_SIZE,&scale,pB,1);
     FloatDistribGPUTensors(pB,cvec,NW*2,2.0);
     SyncStrms(CuStrms,NS);
     uint64_t t2 = GetTimeStamp();
     fprintf(stderr,"time %lu - %lu = %lu \n",t2,t1,t2-t1);
   }
   cudaMemcpy(pBH,pB,NW*W_SIZE*sizeof(float),cudaMemcpyDefault);

   fprintf(stderr," %f %f %f \n",pBH[1],pBH[NW*W_SIZE/2],pBH[NW*W_SIZE-1]);
   return 0;
}
