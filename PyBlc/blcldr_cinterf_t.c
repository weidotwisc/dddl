
#include <stdlib.h>
#include <stdio.h>
#include <sys/time.h> 

#include "blc_loader_interf.h"


int main(int argc, char **argv) { 
  int rank=0,Nranks=1,Nthreads = atoi(argv[1]);
  if (argc>2) {
    rank = atoi(argv[2]);
    Nranks = atoi(argv[3]);
  }
  fprintf(stderr," Running as rank %d with %d ranks \n",rank,Nranks);

  uint64_t ilh = blcldr_Init(10,                                               // 10 batches per thread buffer cap
			      "listfile.txt", 
			      0x7,                                              // mirror and rand_crop FIXME
			      244,244,1001,
			      Nthreads,
			      128, rank, Nranks);
  int j;
  struct timeval start, end;
  gettimeofday(&start, NULL);
  for (j=0; j<30000; j++) { 
    blcldr_batch *bh = blcldr_NextBatch(ilh);
    if (j%10==0) { 
      gettimeofday(&end, NULL);
      fprintf(stderr,"J %d, pB %p, time/10 %ld microsec\n", j,bh,
	      (end.tv_sec*1000000+end.tv_usec) - (start.tv_sec*1000000+start.tv_usec) );
      gettimeofday(&start, NULL);
    }
  }

  blcldr_Finalize(ilh);
  
} /* endmain */
