
#include "blc_ImageLoader.hpp"

int main(int argc, char **argv) { 

  std::vector<std::pair<std::string, int> > IFileVec = CreateImagefileVec("listfile.txt");

  blc_CVLoader CVL(IFileVec,128,244,244,1001,0x7,0,1,0,1 ); 
  long rsize = CVL.QBatchBufBytes();
  

  char *pBatch = new char[rsize+128];
  
  uint64_t cnt=0;
  for (int j=0;j<30;j++) {                                                                    // loop over records read
    CVL.CopyNextBatch(pBatch);                                                  // writes batch to preallocated memory
    cnt+=pBatch[23];
    if (j%10==0) fprintf(stderr,"%d\n",j);
  } /* endfor */
  
  delete[] pBatch;
  return cnt;
}
