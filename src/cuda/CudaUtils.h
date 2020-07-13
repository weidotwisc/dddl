/*
 * CudaUtils.h
 *
 *  Created on: Mar 24, 2016
 *      Author: weiz
 */

#ifndef CUDAUTILS_H_
#define CUDAUTILS_H_
#include <cublas_v2.h>
#include <stdio.h>
namespace dlcomm {
#define cudacall(call)                                                         \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (cudaSuccess != err) {                                                  \
      fprintf(stderr, "CUDA Error:\nFile = %s\nLine = %d\nReason = %s\n",      \
              __FILE__, __LINE__, cudaGetErrorString(err));                    \
      cudaDeviceReset();                                                       \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

#define cublascall(call)                                                       \
  do {                                                                         \
    cublasStatus_t err = (call);                                               \
    if (CUBLAS_STATUS_SUCCESS != err) {                                        \
      fprintf(stderr, "CUBLAS Error:\nFile = %s\nLine = %d\nReason = %d\n",    \
              __FILE__, __LINE__, err);                                        \
      cudaDeviceReset();                                                       \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

class CudaUtils {
public:
  static void setDevice(int id);
  static void memcpyHost2Device(void *dst, const void *src, size_t n);
  static void memcpyDevice2Host(void *dst, const void *src, size_t n);
  static void mycudaMalloc(float **p, size_t n); // allocate n bytes in pointer
                                                 // p, note don't use cudaMalloc
                                                 // as name, as it may cause
                                                 // confusion (i.e., recursive
                                                 // call)
  static void mycudaMallocHost(float **ptr,	size_t size); // added on 2018-10-05 add support to allocate pinned host memory
  static void mycudaFreeHost(float *ptr); // added on 2020-07-13 add support to deallocate pinned host memory
  static void cudaMemcpyDevice2Device(void *dst, const void *src,
                          size_t n); // copy src to dst , on the same device
  static void mycudaFree(float *p);  // cuda free tha pointer on device note
                                    // don't use cudaFree as name, as it may
                                    // cause confusion (i.e., recursive call)
  static void mycudaGetDevice(int *device);
  static void mycudaHostRegister(void *ptr, size_t size);
  static void mycudaStreamCreateSendStream();
  static void mycudaStreamCreateRecvStream();
  static void memcpyHost2DeviceViaStream(void *dst, const void *src, size_t n);
  static void memcpyDevice2HostViaStream(void *dst, const void *src, size_t n);
  static void mycudaDeviceSynchronize();
  static void mycudaStreamSynchronizeSendStream();
  static void mycudaStreamSynchronizeRecvStream();
  static void mycudaStreamSynchronizeDefaultStream();
  // event related
  static void mycudaSendEventCreate();
  static void mycudaRecvEventCreate();
  static void mycudaSendEventRecord();
  static void mycudaRecvEventRecord();
  static void mycudaStreamWaitSendEvent();
  static void mycudaStreamWaitRecvEvent();

  // cublas related calls
  static void mycudaCublasAdd(float *dst, const float *src, size_t n);
  /* static void mycudaCublasScale(float *src, float alpha); */
  static cublasHandle_t getcublasHandle();
  static cublasHandle_t cublasHandle;
};

} /* namespace shmnlc */

#endif /* CUDAUTILS_H_ */
