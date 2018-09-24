

#include "blc_FlipFlop.hpp"

#include <queue>
#include <stdio.h>
#include <unistd.h>

struct blc_BatchRecord {
  uint32_t ctrl;
  uint32_t index;
  void *pBatch;                                                                  // filled in by producer
};


////////////////////////////////////////////////////////////////////////////////
// Double buffering part, Picks up things from the flip-flop as needed 
// based on local buffer status.
////////////////////////////////////////////////////////////////////////////////
class blc_RawLoader { 
protected:
  blc_FlipFlop FF;                                                               // to pick up batches
  std::queue<blc_BatchRecord *> LQ;                                              // buffer to survive read slowdowns
  int N;                                                                         // capacity of buffer
  blc_BatchRecord *pBOut;                                                        // currently provided slot

  blc_BatchRecord *GetBR(void) {
    if (pBOut) pBOut->ctrl=0;                                                    // give outstanding back for reuse
    int S = LQ.size();
    //    fprintf(stderr," --> RawLoader queue size %d cap %d \n",S,N);
    if (S >= N-1) {                                                              // at most one unused slot in queue
      //      fprintf(stderr," INFO: Rawloader queue full!\n");
      pBOut = LQ.front();                                                        // just use one from queue
      LQ.pop();
    }
    else if (S>1) {                                                              // have room for at least 2, but not empty
      blc_BatchRecord *pT = (blc_BatchRecord *)FF.tryget();                      // try to get two records so that LQ grows
      if (pT) LQ.push(pT); 
      usleep(10);
      pT = (blc_BatchRecord *)FF.tryget();
      if (pT) LQ.push(pT);
      pBOut = LQ.front();
      LQ.pop();                                                                  // hand out one of them
    }
    else {                                                                       // we are empty
      fprintf(stderr," INFO: Rawloader queue empty!\n");
      blc_BatchRecord *pT = (blc_BatchRecord *)FF.get();                         // get at least 2 
      if (pT) LQ.push(pT); else return 0;
      pT = (blc_BatchRecord *)FF.get();;
      if (pT) LQ.push(pT); 
      pBOut = LQ.front();
      LQ.pop();                                                                  // hand out one of them
    }
    return pBOut;
  }
  
public:
  blc_RawLoader(int Cap) { N = Cap>5 ? Cap:5; pBOut=0;}

  void *Get(void) {
    return GetBR()->pBatch;
  }

  uint32_t GetWithBufs(void) {
    return GetBR()->index;
  }
};
