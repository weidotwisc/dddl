/*
 * CudaUtils.cpp
 *
 *  Created on: Mar 24, 2016
 *      Author: weiz
 */

#include "CudaUtils.h"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <iostream>

#define MEMORY_ALIGNMENT 4096
#define ALIGN_UP(x, size) (((size_t)x + (size - 1)) & (~(size - 1)))

namespace dlcomm {

cudaStream_t sendStream;
cudaStream_t recvStream;
cudaEvent_t sendEvent;
cudaEvent_t recvEvent;

void CudaUtils::setDevice(int id) {
  std::cout << "Cuda set device id: " << id << std::endl;

  cudacall(cudaSetDevice(id));
}

void CudaUtils::memcpyHost2Device(void *dst, const void *src, size_t n) {
  cudacall(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice));
}

void CudaUtils::memcpyDevice2Host(void *dst, const void *src, size_t n) {
  /* std::cout<<std::hex<<"dst: "<<dst<<" src:"<<src<<std::dec<<"
   * size:"<<n<<std::endl; */
  cudacall(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost));
}

void CudaUtils::mycudaMalloc(float **p, size_t n) {
  cudacall(cudaMalloc((void **)(p), n));
  cudaDeviceSynchronize();
}

void CudaUtils::mycudaMallocHost(float** ptr,size_t size){
	 cudacall(cudaMallocHost((void**)(ptr),size));
  cudaDeviceSynchronize();	
}

void CudaUtils::cudaMemcpyDevice2Device(void *dst, const void *src, size_t n) {
  cudacall(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToDevice));
}

void CudaUtils::mycudaFree(float *p) { cudacall(cudaFree(p)); }

void CudaUtils::mycudaFreeHost(float *p) { cudacall(cudaFreeHost(p)); }

void CudaUtils::mycudaGetDevice(int *device) {
  cudacall(cudaGetDevice(device));
}

void CudaUtils::mycudaHostRegister(void *ptr, size_t size) {
  // cudacall(cudaHostRegister(ptr, size,
  // cudaHostRegisterPortable|cudaHostRegisterPortable));
  cudacall(cudaHostRegister(ptr, size, 0));
  // cudaDeviceSynchronize();
}

void CudaUtils::mycudaStreamCreateSendStream() {
  cudacall(cudaStreamCreateWithFlags(&sendStream, cudaStreamNonBlocking));
  // cudacall(cudaStreamCreate(&sendStream));
}

void CudaUtils::mycudaStreamCreateRecvStream() {
  cudacall(cudaStreamCreateWithFlags(&recvStream, cudaStreamNonBlocking));
  //  cudacall(cudaStreamCreate(&recvStream));
}

/**
 * host 2 device, recieve params
 */
void CudaUtils::memcpyHost2DeviceViaStream(void *dst, const void *src,
                                           size_t n) {
  // cudacall(cudaStreamSynchronize(recvStream));
  cudacall(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, recvStream));
  cudacall(cudaStreamSynchronize(recvStream));
}

/**
 * device 2 host, send gradients
 */
void CudaUtils::memcpyDevice2HostViaStream(void *dst, const void *src,
                                           size_t n) {
  // cudacall(cudaStreamSynchronize(sendStream));
  cudacall(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, sendStream));
  cudacall(cudaStreamSynchronize(sendStream));
}

void CudaUtils::mycudaDeviceSynchronize() { cudacall(cudaDeviceSynchronize()); }

void CudaUtils::mycudaStreamSynchronizeSendStream() {
  cudacall(cudaStreamSynchronize(sendStream));
}

void CudaUtils::mycudaStreamSynchronizeRecvStream() {
  cudacall(cudaStreamSynchronize(recvStream));
}

void CudaUtils::mycudaStreamSynchronizeDefaultStream() {
  cudacall(cudaStreamSynchronize(0));
}

void CudaUtils::mycudaSendEventCreate() {
  cudacall(cudaEventCreate(&sendEvent));
}

void CudaUtils::mycudaRecvEventCreate() {
  cudacall(cudaEventCreate(&recvEvent));
}

void CudaUtils::mycudaSendEventRecord() {
  cudacall(cudaEventRecord(sendEvent, sendStream));
}
void mycudaRecvEventRecord() {
  cudacall(cudaEventRecord(recvEvent, recvStream));
}

// mycudaStreamWaitSendEvent() is always called in the host main thread
void mycudaStreamWaitSendEvent() {
  cudacall(cudaStreamWaitEvent(sendStream, sendEvent, 0));
}
void mycudaStreamWaitRecvEvent() {
  cudacall(cudaStreamWaitEvent(recvStream, recvEvent, 0));
}

cublasHandle_t CudaUtils::cublasHandle;
void CudaUtils::mycudaCublasAdd(float *dst, const float *src, size_t n) {
  float alpha = 1.0;
  cublasHandle_t cHandle = CudaUtils::getcublasHandle();
  cublascall(cublasSaxpy(cHandle, (int)n, &alpha, src, 1, dst, 1));
}
/* void CudaUtils::mycudaCublasScale(float *src, size_t n, float alpha){ */
/*   cublascall(cublasScalEx(getcublasHandle(), */
/* 			n, */
/* 			&alpha, */
/* 			CUDA_R_32F, */
/* 			src, */
/* 			CUDA_R_32F, */
/* 			1, */
/* 			CUDA_R_32F)); */
/* } */

cublasHandle_t CudaUtils::getcublasHandle() {
  if (cublasHandle == NULL) {
    cublascall(cublasCreate(&cublasHandle));
    // cudacall(cublasSetStream(cublasHandle,0));
  }
  return cublasHandle;
}

} /* namespace gadei */
