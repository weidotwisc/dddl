
#include <stdlib.h>
#include <stdio.h>
#include <sys/time.h> 

#include "blc_loader_interf.h"


int main(int argc, char **argv) { 
  int tcap=2;
  int rank=0,Nranks=1,Nthreads = atoi(argv[1]);
  if (argc>2) {
    rank = atoi(argv[2]);
    Nranks = atoi(argv[3]);
  }
  fprintf(stderr," Running as rank %d with %d ranks \n",rank,Nranks);

  float **pI = malloc(sizeof(float*)*Nthreads*(tcap+2));
  float **pB = malloc(sizeof(float*)*Nthreads*(tcap+2));

  int j;
  for (j=0; j<Nthreads*(tcap+2); j++) {
    pI[j] = malloc(sizeof(float)*128*244*244*3);
    pB[j] = malloc(sizeof(float)*128*1001);
  }

  uint64_t ilh = blcldr_InitWithBufs((uint64_t*)pI,(uint64_t*)pB,
				     tcap,                                               // 10 batches per thread buffer cap
				     "listfile.txt", 
				     0x7,                                              // mirror and rand_crop FIXME
				     244,244,1001,
				     Nthreads,
				     128, rank, Nranks);
  struct timeval start, end;
  gettimeofday(&start, NULL);
  for (j=0; j<50; j++) { 
    uint64_t index = blcldr_NextBatchWithBufs(ilh);
    if (j%10==0) { 
      gettimeofday(&end, NULL);
      fprintf(stderr,"J %d, pB %lu, time/10 %ld microsec\n", j,index,
	      (end.tv_sec*1000000+end.tv_usec) - (start.tv_sec*1000000+start.tv_usec) );
      gettimeofday(&start, NULL);
    }
  }

  blcldr_Finalize(ilh);
  
} /* endmain */
