
#include <mpi.h>

#include <cuda_runtime_api.h>
#include <cuda.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <sys/time.h>
#include <unistd.h>
#include <time.h>
#include <iostream>
#include "nccl.h"
uint64_t GetTimeStamp() {
    struct timeval tv;
    gettimeofday(&tv,NULL);
    return tv.tv_sec*(uint64_t)1000000+tv.tv_usec;
}

int blcsnc_rsrc_init=0;
cublasHandle_t blcsnc_cubh;

pthread_t blcsnc_thr;
long blcsnc_cnt;
float *blcsnc_buf;                // exactly on reduction in background for now
int blcsnc_ctrl=0;

//////////////////////////////////////////////////////////////////////////////
inline void 
utl_pwait(int *var, int val) {
  struct timespec ts,ts2;
  ts.tv_sec = 0;
  ts.tv_nsec = 100000;
  while (true) {
    if ( (*var)==val) return;
     nanosleep(&ts,&ts2);
    //    sched_yield();
  }
}
inline void 
utl_atomicinc(int *var) { 
  __sync_fetch_and_add(var,1);
}

inline void
utl_atomicdec(int *var) { 
  __sync_fetch_and_sub(var,1);
}


///////////////////////////////////////////////////////////////////////////////
// background thread function
///////////////////////////////////////////////////////////////////////////////
void *blcsnc_TFunc(void *ptr) { 
  for (;;) {
    // fprintf(stderr,"XXX waiting for status change to 1 %d ",blcsnc_ctrl);
    utl_pwait(&blcsnc_ctrl,1);
    // fprintf(stderr,"XXX starting allreduce ");
    MPI_Allreduce(MPI_IN_PLACE, blcsnc_buf, blcsnc_cnt, MPI_FLOAT, MPI_SUM,MPI_COMM_WORLD);
    utl_atomicdec(&blcsnc_ctrl);
    // fprintf(stderr,"XXX set availability %d\n", blcsnc_ctrl);
  }
}


extern "C" {
#include "blc_sync_interf.h"
  



// void blcsnc_Init(char *mode) {
//   int pr;
//   if (MPI_Initialized(&pr)!=MPI_SUCCESS) {
//     fprintf(stderr," Failed to execute MPI_Initialized!, Aborting ...\n");
//     abort();
//   }
//   if (pr!=0) return;
//   if (MPI_Init_thread(0, 0,MPI_THREAD_SERIALIZED,&pr)!=MPI_SUCCESS) {
//     fprintf(stderr," Failed to execute MPI_Init_thread!, Aborting ...\n");
//     abort();
//   }
//   if (pr>=MPI_THREAD_SERIALIZED) {} else {
//     fprintf(stderr," MPI_THREAD_SERIALIZED not supported\n");
//     exit(8);
//   }
//   pthread_create(&blcsnc_thr,0,&blcsnc_TFunc,0);                                // mpi will kill process, so we don't clean up
// }
/*
void blcsnc_Init(char *mode) {
  int provided, claimed;
  MPI_Init_thread(0, 0, MPI_THREAD_MULTIPLE,
                  &provided); // just ask for  MPI_THREAD_MULTIPLE for now
  if (provided < MPI_THREAD_MULTIPLE) {
    std::cerr << " the provided level MPI thread support is " << provided
              << std::endl;
    exit(1);
  }else{
    std::cout<<" mpi runs at MPI_THREAD_MULTIPLE level"<<std::endl;
  }
  
}*/

/**
 * weiz 2020-01-14 seperate mulithreaded model and single mode and compare the performance differenece
 * this is the multi-threaded mode
 */
void blcsnc_Init_mt(char *mode){
	 int pr;
	  if (MPI_Initialized(&pr)!=MPI_SUCCESS) {
	    fprintf(stderr," Failed to execute MPI_Initialized!, Aborting ...\n");
	    abort();
	  }
	  if (pr!=0) return;
	  if (MPI_Init_thread(0, 0,MPI_THREAD_MULTIPLE,&pr)!=MPI_SUCCESS) {
	    fprintf(stderr," Failed to execute MPI_Init_thread!, Aborting ...\n");
	    abort();
	  }
	  if (pr>=MPI_THREAD_SERIALIZED) {} else {
	    fprintf(stderr," ERROR: MPI_THREAD_SERIALIZED not supported\n");
	    exit(8);
	  }
	  if (pr>=MPI_THREAD_MULTIPLE) {} else {
	    fprintf(stderr," Warning: MPI_THREAD_MULTIPLE not supported\n");
	  }
	  printf("MPI THREAD MULTI THREAD MODE \n");
}


void blcsnc_Init_single(char *mode){
	 int pr;
	  if (MPI_Initialized(&pr)!=MPI_SUCCESS) {
	    fprintf(stderr," Failed to execute MPI_Initialized!, Aborting ...\n");
	    abort();
	  }
	  if (pr!=0) return;
	  if (MPI_Init_thread(0, 0,MPI_THREAD_SINGLE,&pr)!=MPI_SUCCESS) {
	    fprintf(stderr," Failed to execute MPI_Init_thread!, Aborting ...\n");
	    abort();
	  }

	  if (pr!=MPI_THREAD_SINGLE)  {
	    fprintf(stderr," Warning: MPI_THREAD_SINGLE request returned w/ %d \n", pr);
	  }
	  printf("MPI THREAD SINGLE MODE \n");
}

void blcsnc_Init(char *mode) {
	char *mpiMode = getenv("DLCOMM_MPI_MODE");
	if(mpiMode != NULL && strcmp(mpiMode, "SINGLE")==0){
		blcsnc_Init_single(mode);
	}else{
		blcsnc_Init_mt(mode);
	}
}



void pyblc_CreateStrms(cudaStream_t *S, int N) {
  for (int k=0; k<N; k++) {
    cudaError_t cuerr = cudaStreamCreate(&(S[k]));
    if ( cudaSuccess!=cuerr ) {
      fprintf(stderr," Failed to create cuda stream %d\n",cuerr);
      abort();
    }
  }
}


void pyblc_SyncStrms(cudaStream_t *S, int N) {
  for (int k=0; k<N; k++) {
    cudaError_t cuerr = cudaStreamSynchronize(S[k]);
    if (cudaSuccess!=cuerr) {
      fprintf(stderr," cudastreamsync failed %ld!\n",cuerr);
      abort();
    }
  }
}
  
void blcsnc_FloatGatherGPUTensors(float *pBuf, uint64_t *cvec,long L) {
  long j;
  long offset=0;
  for (j=0;j<L;j+=2) {
    cudaMemcpy(pBuf+offset,(void*)cvec[j+1],cvec[j],cudaMemcpyDefault);
    offset+=(cvec[j]/sizeof(float));
  }
}    

void blcsnc_FloatDistribGPUTensors(float *pBuf, uint64_t *cvec,long L, float scale) {
  long j;
  long offset=0;
  if (blcsnc_rsrc_init==0) { 
    if ( cublasCreate(&blcsnc_cubh) != CUBLAS_STATUS_SUCCESS) {
      fprintf (stderr,"CUBLAS initialization failed\n");
      abort();
    }
    else fprintf(stderr,"blcsnc cublas handle created \n");
    blcsnc_rsrc_init=1;
  }
  for (j=0;j<L;j+=2) {
    cudaMemcpy((void*)cvec[j+1],pBuf+offset,cvec[j],cudaMemcpyDefault);
    long Nfl = (cvec[j]/sizeof(float));
    offset+=Nfl;
    
    cublasSscal(blcsnc_cubh,Nfl,&scale,(float*)cvec[j+1],1);
  }
}    

uint64_t blcsnc_SubmitFloatAllreduce(float *buf, long cnt) {
  //  uint64_t t1 = GetTimeStamp();
  blcsnc_buf = buf;
  blcsnc_cnt = cnt;
  utl_atomicinc(&blcsnc_ctrl);
  // fprintf(stderr,"XXX set status to 1 %d\n",blcsnc_ctrl);
  //  uint64_t t2 = GetTimeStamp();
  // fprintf(stderr,"XXX mpi iallreduce submission time %lu - %lu = %lu \n",t2,t1,t2-t1);
  return 1;
}


void blcsnc_RetrieveFloatAllreduce( uint64_t hdl) {
  //  uint64_t t1 = GetTimeStamp();
  // fprintf(stderr,"XXX waiting for status to 0 %d",blcsnc_ctrl);
  utl_pwait(&blcsnc_ctrl,0);
  //  uint64_t t2 = GetTimeStamp();
  // fprintf(stderr,"XXX mpi wait time %lu - %lu = %lu \n",t2,t1,t2-t1);
}


void blcsnc_FloatAllreduce(float *buf, int cnt) { 
  MPI_Allreduce(MPI_IN_PLACE, buf, cnt, MPI_FLOAT, MPI_SUM,MPI_COMM_WORLD);
}

void blcsnc_Broadcast(float *buf, int cnt) { 
  MPI_Bcast(buf,cnt,MPI_FLOAT,0,MPI_COMM_WORLD);
}

    
void blcsnc_Barrier(void) { 
  MPI_Barrier(MPI_COMM_WORLD);
}

void blcsnc_Finalize(void) {
  MPI_Finalize();
}
    
long blcsnc_QRank(void) { 
  int lrank;
  MPI_Comm_rank(MPI_COMM_WORLD,&lrank);
  return lrank;
}
    
long blcsnc_QNranks(void) {
  int N;
  MPI_Comm_size(MPI_COMM_WORLD,&N);
  return N;
}
    
uint64_t blcsnc_PrepareCudaHostBuf(uint64_t sz_bytes) {
  char *buf=0;
  cudaMallocHost((void**)&buf,sz_bytes);
  // fprintf(stderr,"blcsnc cudamallochost %lu bytes pinned on CPU \n",sz_bytes);
  return (uint64_t)buf;
}

uint64_t blcsnc_PrepareCudaDevBuf(uint64_t sz_bytes) {
  char *buf=0;
  cudaMalloc((void**)&buf,sz_bytes);
  // fprintf(stderr,"blcsnc Allocated %lu bytes on GPU\n",sz_bytes);
  return (uint64_t)buf;
}

void blcsnc_CuMemCopy(void *pTgt, void *pSrc, uint64_t sz) { 
    cudaMemcpy(pTgt,pSrc,sz,cudaMemcpyDefault);
}

void blcsnc_DeviceSync(void) { 
  cudaDeviceSynchronize();
}

}

/** added on 2019-02-22 to support NCCL as a replacement for DDL **/
#define CUDACHECK(cmd) do {                         \
  cudaError_t e = cmd;                              \
  if( e != cudaSuccess ) {                          \
  printf("Cuda failure %s:%d '%s'\n",             \
	 __FILE__,__LINE__,cudaGetErrorString(e));   \
  exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)

#define NCCLCHECK(cmd) do {                         \
  ncclResult_t r = cmd;                             \
  if (r!= ncclSuccess) {                            \
    printf("NCCL failure %s:%d '%s'\n",             \
        __FILE__,__LINE__,ncclGetErrorString(r));   \
    exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)

int blcsnc_strm_init=0;
cudaStream_t blcsnc_custrm;
ncclComm_t blcsnc_comm;

void blcsnc_GatherGPUTensors(void *buf, uint64_t *map, long L) {              /* map has sizes in bytes */
   long j;
   long offset=0;
   char *pBuf = (char *)buf;
   for (j=0;j<L;j+=2) {
     cudaMemcpy(pBuf+offset,(void*)map[j+1],map[j],cudaMemcpyDefault);
     offset+=(map[j]);
   }
 } /* endfunction */

 void blcsnc_DistribGPUTensors(void *buf, uint64_t *map,long L){              /* map has sizes in bytes */
   char *pBuf = (char *)buf;
   long j;
   long offset=0;
   for (j=0;j<L;j+=2) {
     cudaMemcpy((void*)map[j+1],pBuf+offset,map[j],cudaMemcpyDefault);
     long Nfl = (map[j]);
     offset+=Nfl;
   }
} /* endfunction */
 void blcsnc_N2Allreduce(void *buf, long cnt, int type) {                      /* cnt is number of elements */
    if (blcsnc_strm_init==0) {
      CUDACHECK(cudaStreamCreate(&blcsnc_custrm));
      blcsnc_strm_init=1;
      int proc = blcsnc_QRank();
      int nProcs = blcsnc_QNranks();
      ncclUniqueId ncclId;
      if (proc==0) {
	NCCLCHECK(ncclGetUniqueId(&ncclId));
      }
      MPI_Bcast(&ncclId, sizeof(ncclId), MPI_BYTE, 0, MPI_COMM_WORLD);              // nccl-id ties ranks together
      NCCLCHECK(ncclCommInitRank(&blcsnc_comm,nProcs,ncclId,proc));                             // make a communicator for the rank
    }
    if (type==0)
      NCCLCHECK(ncclAllReduce(buf,buf,cnt,ncclFloat32,ncclSum,blcsnc_comm,blcsnc_custrm));   // in place deduced from sbuf==rbuf
    else
      NCCLCHECK(ncclAllReduce(buf,buf,cnt,ncclFloat16,ncclSum,blcsnc_comm,blcsnc_custrm));   // in place deduced from sbuf==rbuf
    CUDACHECK(cudaStreamSynchronize(blcsnc_custrm));
  }

  void blcsnc_N2Broadcast(void *buf, long cnt, int type) {                               /* cnt is number of elements */
    if (blcsnc_strm_init==0) {
      CUDACHECK(cudaStreamCreate(&blcsnc_custrm));
      blcsnc_strm_init=1;
      int proc = blcsnc_QRank();
      int nProcs = blcsnc_QNranks();
      ncclUniqueId ncclId;
      if (proc==0) {
	NCCLCHECK(ncclGetUniqueId(&ncclId));
      }
      MPI_Bcast(&ncclId, sizeof(ncclId), MPI_BYTE, 0, MPI_COMM_WORLD);              // nccl-id ties ranks together
      NCCLCHECK(ncclCommInitRank(&blcsnc_comm,nProcs,ncclId,proc));                             // make a communicator for the rank
    }
    if (type==0)
      NCCLCHECK(ncclBroadcast(buf,buf,cnt,ncclFloat32,0,blcsnc_comm,blcsnc_custrm));   // in place deduced from sbuf==rbuf
    else
      NCCLCHECK(ncclBroadcast(buf,buf,cnt,ncclFloat16,0,blcsnc_comm,blcsnc_custrm));   // in place deduced from sbuf==rbuf
    CUDACHECK(cudaStreamSynchronize(blcsnc_custrm));
}
 /** end of added on 2019-02-22 to support NCCL as a replacement for DDL **/
