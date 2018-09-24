
#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#include "blc_sync_interf.h"


#define NUMFLOATS 100000000

int main(int argc, char **argv) { 
  blcsnc_Init("dummy");
  long Nranks = blcsnc_QNranks();
  long rank = blcsnc_QRank();
  fprintf(stderr, " Rank %ld of total %ld ranks\n",rank,Nranks);

  float *pBuf = malloc(NUMFLOATS*sizeof(float)+128);
  if (pBuf==0) { fprintf(stderr," Malloc failed on host. Aborting.\n"); abort();}

  long j,k;

  fprintf(stderr, "\n\n============== Testing AllReduce =================\n");

  for (k=0; k<3; k++) { 
    for (j=0; j<NUMFLOATS; j++)
      pBuf[j] = j%1000;
    fprintf(stderr," initialized input\n");
    //    pBuf[10]=0;
    struct timeval start, end;

    gettimeofday(&start, NULL);
    blcsnc_FloatAllreduce(pBuf,NUMFLOATS);
    gettimeofday(&end, NULL);
    fprintf(stderr,"[%ld] Single call time %ld microsec\n",rank,
	    (end.tv_sec*1000000+end.tv_usec) - (start.tv_sec*1000000+start.tv_usec) );
    
    for (j=0; j<NUMFLOATS; j++)
      if ( fabs(pBuf[j]-1.0*(j%1000)*Nranks) > 0.1) 
	fprintf(stderr," result mismatch pos %d %f %f \n",j,pBuf[j],1.0*(j%1000)*Nranks);
    fprintf(stderr,"test complete\n");
  } /* endfor repetitions */
  sleep(2);
  fprintf(stderr, "\n\n============== Testing SubAllReduce =================\n");

  for (k=0; k<3; k++) { 
    for (j=0; j<NUMFLOATS; j++)
      pBuf[j] = j%1000;

    //    pBuf[10]=0;
    
    struct timeval start, end;
    gettimeofday(&start, NULL);
    uint64_t hdl = blcsnc_SubmitFloatAllreduce(pBuf,NUMFLOATS);
    blcsnc_RetrieveFloatAllreduce(hdl);
    gettimeofday(&end, NULL);
    fprintf(stderr,"Single call time %ld microsec\n",
	    (end.tv_sec*1000000+end.tv_usec) - (start.tv_sec*1000000+start.tv_usec) );
    
    for (j=0; j<NUMFLOATS; j++)
      if ( fabs(pBuf[j]-1.0*(j%1000)*Nranks) > 0.1) 
	fprintf(stderr," result mismatch pos %d %f %f \n",j, pBuf[j],1.0*(j%1000)*Nranks);

  } /* endfor repetitions */


  blcsnc_Finalize();
}
