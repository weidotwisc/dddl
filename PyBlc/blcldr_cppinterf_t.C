

#include <stdlib.h>
#include <stdio.h>
#include <sys/time.h> 

#include "blc_ImageLoader.hpp"

////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv) { 
  int Nthreads = atoi(argv[1]);

  blc_ImageLoader IL(10,                                                       // 10 slots per thread
		     "listfile.txt",
		     0x3,                                                      // mirror and rand-crop
		     244,244,1001,                                             // image dims and label dim
		     Nthreads,
		     128,                                                      // batchsize
		     0,1);                                                     // rank and number of ranks

  struct timeval start, end;
  gettimeofday(&start, NULL);
  for (int j=0;j<10000; j++) {

    char *pBatch = (char *)IL.Get();
    
#ifdef RAUS
    for (int k=0;k<64;k++) { 
      fprintf(stderr,"image read label %lu last %lx\n",
	      *(uint64_t*)(pBatch+k*(8+244*244*3)),
	      *(uint64_t*)(pBatch+(k+1)*(8+244*244*3)-8)); 
    }
    fprintf(stderr,"==== receiver: batch end =======\n");
#endif
    if (j%10==0) { 
      gettimeofday(&end, NULL);
      fprintf(stderr,"J %d, pB %p, time/10 %ld microsec\n", j,pBatch,
	      (end.tv_sec*1000000+end.tv_usec) - (start.tv_sec*1000000+start.tv_usec) );
      gettimeofday(&start, NULL);
    }
  }
} /* endmain */
