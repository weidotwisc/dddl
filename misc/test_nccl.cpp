#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#include <cuda_runtime_api.h>
#include <cuda.h>
#include <cublas_v2.h>
#include <sys/time.h>
#include <unistd.h>
#include <time.h>
#include <iostream>
#include "nccl.h"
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
/**
 * Test https://github.com/NVIDIA/nccl/issues/51
 * Split mpi ranks in groups, and each group share one nccl comm id, so they could do their own allreduce, and bcast
 */
int world_rank = 0;
int world_sz = 0;
int group_rank = 0;
int group_sz =0;
ncclUniqueId ncclID;
ncclComm_t ncclComm;
cudaStream_t stream;
void mpi_init(){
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
	  MPI_Comm_size(MPI_COMM_WORLD, &world_sz);
	  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
}

void nccl_init(int  gpus_per_group, int gpus_per_server){
	// step 0, set device id (although in if pytorch code has done this, we dont have to do it in here
	int gpuID = world_sz % gpus_per_server;
	CUDACHECK(cudaSetDevice(gpuID));

	// step 1 creates unique nccl ID
	MPI_Comm mpicomm;
	int group = world_rank/gpus_per_group;
	MPI_Comm_split(MPI_COMM_WORLD, group, world_rank, &mpicomm);
	MPI_Comm_size(mpicomm, &group_sz);
	MPI_Comm_rank(mpicomm, &group_rank);
	NCCLCHECK(ncclGetUniqueId(&ncclID));
	MPI_Bcast(&ncclID, NCCL_UNIQUE_ID_BYTES, MPI_CHAR, 0, mpicomm);

	// step 2 initialize ncclComm
	int ret = ncclCommInitRank(&ncclComm, group_sz, ncclID, group_rank);
	if(ret != ncclSuccess){
		printf("failed to get proper ncclid\n");
		exit(-1);
	}else{
	  //printf("world_rank %d, group_rank %d, ncclID %d \n", world_rank, group_rank, ncclID);
	}

	// step 3 initialize stream
	CUDACHECK(cudaStreamCreate(&stream));
}

void nccl_finalize(){
  ncclCommDestroy(ncclComm);
}

void mpi_finalize(){
  MPI_Finalize();
}

void print_array(float *buf_cpu, int buf_cnt){
  for(int i = 0; i < buf_cnt;++i){
    printf("%.2f ", buf_cpu[i]);
  }
  printf("\n");
}

float get_desired_reduced_result(int gpus_per_group){
  int group = world_rank / gpus_per_group;
  int start = group*(gpus_per_group);
  int end = start + gpus_per_group - 1;
  float result = (start+end)*gpus_per_group/2;
  return result;
}

void test_nccl_split(int gpus_per_group, int gpus_per_server){
	// step 0, init mpi
	mpi_init();
	// step 1, create nccl communicators
	nccl_init(gpus_per_group, gpus_per_server);

	// step 2, create buffers
	
	size_t buf_cnt = 4;
	size_t  buf_sz = sizeof(float) * buf_cnt;
       	float *buf_gpu;
	CUDACHECK(cudaMalloc((void**) (&buf_gpu), buf_sz));
	float *buf_cpu = (float *) malloc(buf_sz);
	for(size_t i = 0;  i < buf_cnt; ++i){
	  buf_cpu[i] = world_rank;
	}
	CUDACHECK(cudaMemcpy(buf_gpu, buf_cpu, buf_sz, cudaMemcpyHostToDevice));
	
	// step 3, bcast
	//NCCLCHECK(ncclBroadcast(buf_gpu,buf_gpu,buf_cnt,ncclFloat32,0, ncclComm,stream));
	CUDACHECK(cudaMemcpy( buf_cpu, buf_gpu, buf_sz, cudaMemcpyDeviceToHost));
	if(group_rank == group_sz-1){
	  print_array(buf_cpu, buf_cnt);
	}
	
	// step 3.5 with barrier 
	MPI_Barrier(MPI_COMM_WORLD);
	if(world_rank==0){
	  printf("-----------------\n");
	}
	// step 4, allreduce
	NCCLCHECK(ncclAllReduce(buf_gpu,buf_gpu,buf_cnt,ncclFloat32,ncclSum, ncclComm,stream)); 
	CUDACHECK(cudaMemcpy( buf_cpu, buf_gpu, buf_sz, cudaMemcpyDeviceToHost));
	if(group_rank == group_sz-1){
	  print_array(buf_cpu, buf_cnt);
	}
	
	// step 5, check results
	bool passed = true;
	float _r = get_desired_reduced_result(gpus_per_group);
	for(size_t i = 0; i < buf_cnt; ++i){
	  if(buf_cpu[i] != _r){
	    passed = false;
	  }
	}
	if(passed){
	  printf("r[%d] PASSED \n", world_rank);
	}else{
	  printf("r[%d] FAILED \n", world_rank);
	}

	// step 6, free buffers
	free(buf_cpu);
	CUDACHECK(cudaFree(buf_gpu));
	// last step , nccl and mpi finalize
	nccl_finalize();
	mpi_finalize();

}

int main(int argc, char **argv){
	if(argc != 3){
		printf("test_nccl #gpus_per_group #gpus_per_server");
	}else{
		int gpus_per_group = atoi(argv[1]);
		int gpus_per_server = atoi(argv[2]);
		test_nccl_split(gpus_per_group, gpus_per_server);
	}
}

