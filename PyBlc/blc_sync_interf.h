

#include <stdint.h>

void blcsnc_Init(char *mode); 
void blcsnc_Finalize(void);

long blcsnc_QRank(void);
long blcsnc_QNranks(void);

uint64_t blcsnc_PrepareCudaHostBuf(uint64_t sz_bytes);
uint64_t blcsnc_PrepareCudaDevBuf(uint64_t sz_bytes);
void blcsnc_FloatGatherGPUTensors(float *pBuf, uint64_t *cvec,long L);
void blcsnc_FloatDistribGPUTensors(float *pBuf, uint64_t *cvec,long L,float scale);
void blcsnc_FloatAllreduce(float *buf, int cnt);
void blcsnc_Broadcast(float *buf, int cnt);
void blcsnc_Barrier(void);
void blcsnc_CuMemCopy(void *pTgt, void *pSrc, uint64_t sz);                    /* cuda memcpy wrapper */
void blcsnc_DeviceSync(void);

uint64_t blcsnc_SubmitFloatAllreduce(float *buf, long cnt);
void blcsnc_RetrieveFloatAllreduce(uint64_t hdl);

#ifdef U_XMultiThread
void blcsnc_FloatXAllreduce(float *buf, int cnt);
#endif

/** added on 2019-02-22 to support NCCL as a replacement for DDL **/
#define BLCSNC_FLOAT 0
#define BLCSNC_HALF  1
void blcsnc_GatherGPUTensors(void *buf, uint64_t *map, long L);                /* map has sizes in bytes */
void blcsnc_DistribGPUTensors(void *pBuf, uint64_t *map,long L);               /* map has sizes in bytes */
void blcsnc_N2Allreduce(void *buf, long cnt, int type);                        /* cnt is number of elements */
void blcsnc_N2Broadcast(void *buf, long cnt, int type);
/** end of added on 2019-02-22 to support NCCL as a replacement for DDL **/
