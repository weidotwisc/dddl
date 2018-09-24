
#ifndef _BLC_IMAGELOADER_HPP_
#define _BLC_IMAGELOADER_HPP_

#include "blc_RawLoader.hpp"
#include "blc_CVLoader.hpp"
#include "randsrc.hpp"

#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <sched.h>

////////////////////////////////////////////////////////////////////////////////
// Parameters for a loader thread
////////////////////////////////////////////////////////////////////////////////
struct blc_LoadThrInput { 
  float **pIB,**pLB;
  std::vector<std::pair<std::string, int> >*pIFV;
  uint64_t batch_size,resize_height,resize_width, label_size;
  uint64_t Nranks, rank;                                                        // own rank and total number of ranks
  uint64_t Nthr,trank;                                                          // number of threads and which thread
  blc_FlipFlop *pFF;                                                            // pointer to flipflop to put data to
  uint64_t tbufcap;                                                             // number of slots in the memory pool
  uint64_t augmode;
  int *pTerminator;                                                             // when nonzero, threads stop
};


////////////////////////////////////////////////////////////////////////////////
std::vector<std::pair<std::string, int> >
CreateImagefileVec(const char *filelist) { 
  std::vector<std::pair<std::string, int> >  imageFilesVec;
  
  fprintf(stderr,"Opening file %s \n", filelist);
  std::ifstream infile(filelist);
  std::string line;
  size_t pos;
  int label;

  if (!infile) {
    fprintf(stderr,"ERROR ImageLoader, unable to open file with input set %s \n",filelist);
    abort();
  }
  while (std::getline(infile, line)) {
    pos = line.find_last_of(' ');
    label = atoi(line.substr(pos + 1).c_str());
    imageFilesVec.push_back(std::make_pair(line.substr(0, pos), label));
  }
  std::cout << "A total of " << imageFilesVec.size() << " images.\n";
  return imageFilesVec;
}

void RandomizeImFileVec(std::vector<std::pair<std::string, int> >& imgFiles, sutl_RandomSrc& rsrc) {
  
  long int range = imgFiles.size();
  if(range == 0 ) return;
  
  printf("Randomly swapping images\n");
  
  int cnt, idx1, idx2;
  for (cnt=0;cnt<range*3;cnt++) {                                               // every element travels ~6 times
    idx1 = rsrc.Framerand(range);
    idx2 = rsrc.Framerand(range);
    if(idx1!=idx2) {
      std::swap(imgFiles[idx1], imgFiles[idx2]);
      cnt++;
    }
  }
}




////////////////////////////////////////////////////////////////////////////////
// Function executed in a loader thread
////////////////////////////////////////////////////////////////////////////////
void *blc_ImageProducer(void *ptr) { 
  //  fprintf(stderr," thread started with arg %p\n",ptr);
  blc_LoadThrInput I = *((blc_LoadThrInput *)ptr);                              // make copy of input! 

  blc_BatchRecord *pTmpBR,*pBRs;
  //  fprintf(stderr," Allocating %d records \n",I.Nslots);
  pBRs = new blc_BatchRecord[I.tbufcap];                                        // memory to be used
  if (pBRs==0) { fprintf(stderr," allocation failed, aborting!\n"); abort();}

  blc_CVLoader CVL(*I.pIFV,
		   I.batch_size,I.resize_height,I.resize_width,I.label_size,
		   I.augmode,
		   I.rank,I.Nranks,I.trank,I.Nthr ); 
  long rsize = CVL.QBatchBufBytes();

  for (int j=0; j<I.tbufcap; j++) {
    pBRs[j].ctrl = 0;                                                           // ready for polulation by loader thread
    pBRs[j].pBatch= new char[rsize+128]; 
    if (pBRs[j].pBatch==0) { 
      fprintf(stderr," allocation failed, aborting!\n"); abort();
    }
  }

  for (;;) {                                                                    // loop over records read
    pTmpBR=0;
    for(;;) {                                                                   // wait for slot to become free
      for (int k=0;k<I.tbufcap;k++) {                                           // try all slots
	if (pBRs[k].ctrl==0) {                                                  // the 'sync' for the tryget makes sure we see the reset
	  pTmpBR = &(pBRs[k]);                                                  // grab usable slot
	  break;
	}
      } /* endfor */
      if (*I.pTerminator!=0) {
	//      fprintf(stderr," Termination received, thread returning \n");
	pthread_exit(0);                                                          // end the thread
      }
      if (pTmpBR) break; else usleep(100);                                      // try not to burn CPU
    }
    pTmpBR->ctrl=1;                                                             // set as used
    CVL.CopyNextBatch(pTmpBR->pBatch);                                          // writes batch to preallocated memory

    while (!I.pFF->tryadd((uint64_t)pTmpBR)) {
      if (*I.pTerminator!=0) {
	// fprintf(stderr," Termination received, thread returning \n");
	pthread_exit(0);                                                          // end the thread
      }
      usleep(100);
    }                                                                           // submit to receiver, where it is queued
  } /* endfor */
  return 0;                                                                     
} /* endfunction */


////////////////////////////////////////////////////////////////////////////////
// Function executed in a loader thread
////////////////////////////////////////////////////////////////////////////////
void *blc_ImageProducerWithBufs(void *ptr) { 
  //  fprintf(stderr," thread started with arg %p\n",ptr);
  blc_LoadThrInput I = *((blc_LoadThrInput *)ptr);                              // make copy of input! 

  blc_BatchRecord *pTmpBR,*pBRs;
  //  fprintf(stderr," Allocating %d records \n",I.Nslots);
  pBRs = new blc_BatchRecord[I.tbufcap];                                        // room for batch records
  if (pBRs==0) { fprintf(stderr," allocation failed, aborting!\n"); abort();}

  blc_CVLoader CVL(*I.pIFV,
		   I.batch_size,I.resize_height,I.resize_width,I.label_size,
		   I.augmode,
		   I.rank,I.Nranks,I.trank,I.Nthr ); 

  for (int j=0; j<I.tbufcap; j++) {
    pBRs[j].ctrl = 0;                                                           // ready for polulation by loader thread
    pBRs[j].index = I.trank*I.tbufcap+j;
    pBRs[j].pBatch=0;
  }

  for (;;) {                                                                    // loop over records read
    pTmpBR=0;
    for(;;) {                                                                   // wait for slot to become free
      for (int k=0;k<I.tbufcap;k++) {                                           // try all slots
	if (pBRs[k].ctrl==0) {                                                  // the 'sync' for the tryget makes sure we see the reset
	  pTmpBR = &(pBRs[k]);                                                  // grab usable slot
	  break;
	}
      } /* endfor */
      if (*I.pTerminator!=0) {
	//      fprintf(stderr," Termination received, thread returning \n");
	pthread_exit(0);                                                          // end the thread
      }
      if (pTmpBR) break; else usleep(100);                                      // try not to burn CPU
    }
    pTmpBR->ctrl=1;                                                             // set as used
    CVL.CopyNextBatchImagesandLabels(I.pIB[pTmpBR->index],I.pLB[pTmpBR->index]);
    while (!I.pFF->tryadd((uint64_t)pTmpBR)) {
      if (*I.pTerminator!=0) {
	//      fprintf(stderr," Termination received, thread returning \n");
	pthread_exit(0);                                                          // end the thread
      }
      usleep(100);
    }                     // submit to receiver, where it is queued
  } /* endfor */
  return 0;                                                                     // FIXME: later graceful exit
} /* endfunction */



////////////////////////////////////////////////////////////////////////////////
// Creates Nthr threads, each loads from a subsection of a file list based 
// on rank. Each thread uses a fixed set of buffers to store results 
// and hands pointers to buffers to the flip-flop of the underlying raw loader
////////////////////////////////////////////////////////////////////////////////
class blc_ImageLoader : protected blc_RawLoader { 
  blc_LoadThrInput *Inps;
  pthread_t *pT;
  int Nthreads;
  blc_LoadThrInput Inp;
  int Terminator;
  std::vector<std::pair<std::string, int> > IFileVec;
public:
  void Terminate(void) {
    Terminator=1;
    __sync_synchronize();
    fprintf(stderr," blc_Imageloader: Termination set\n");
    for (int j=0; j<Nthreads;j++)
      pthread_join(pT[j],0);
    fprintf(stderr," blc_Imageloader: Threads joined \n");
  }

  ~blc_ImageLoader(void) { 
    delete[] Inps;
    delete[] pT;
  }

  blc_ImageLoader(uint64_t cap,                                                 // buf capacity per thread
		  const char * filelist,                                        // files to read
		  uint64_t augmode,                                             // which data augs
		  uint64_t wdth,uint64_t hght,uint64_t lblsz,                   // data format
		  uint64_t Nthr,                                                // number of reader threads
		  uint64_t bs,                                                  // batchsize      
		  uint64_t rank, uint64_t Nranks)                               // for partitioning of filelist
    : blc_RawLoader(Nthr*cap) {                                          

    IFileVec  = CreateImagefileVec(filelist);                                   // read file list
    sutl_RandomSrc rsrc;
    if (augmode&BLC_AUG_NOIMGORDERRAND) {}
    else RandomizeImFileVec(IFileVec,rsrc);                                     // randomize
    Terminator = 0;
    Inp.pIB  = 0;
    Inp.pLB  = 0;
    Inp.pIFV = &IFileVec;
    Inp.batch_size = bs;
    Inp.augmode = augmode;
    Inp.resize_width = wdth;
    Inp.resize_height = hght;
    Inp.label_size = lblsz;
    Inp.Nranks = Nranks;
    Inp.rank = rank;
    Inp.tbufcap = cap+2;                                                        // more free slots than rec cap!
    Inp.pFF = &this->FF;
    Inp.Nthr = Nthr;
    Inp.pTerminator = &Terminator;                                              // make accessible to threads

    pT = new pthread_t[Nthr];
    Nthreads = Nthr;
    Inps = new blc_LoadThrInput[Nthr];
    
    for (int j=0; j<Nthr; j++) {
      Inps[j] = Inp;
      Inps[j].trank = j;
      int errn;
      if (0!=(errn=pthread_create(&(pT[j]),0,&blc_ImageProducer,&(Inps[j]))))
	fprintf(stderr," thread creation failed with error %d \n",errn);
    }

    fprintf(stderr," Threads created \n");
  } /* endmethod */

  blc_ImageLoader(uint64_t *ibufs, uint64_t *lbufs,
		  uint64_t cap,                                                 // buf capacity per thread
		  const char * filelist,                                        // files to read
		  uint64_t augmode,                                             // which data augs
		  uint64_t wdth,uint64_t hght,uint64_t lblsz,                   // data format
		  uint64_t Nthr,                                                // number of reader threads
		  uint64_t bs,                                                  // batchsize      
		  uint64_t rank, uint64_t Nranks)                               // for partitioning of filelist
    : blc_RawLoader(Nthr*cap) {                                          

    IFileVec  = CreateImagefileVec(filelist);                                   // read file list
    sutl_RandomSrc rsrc;
    RandomizeImFileVec(IFileVec,rsrc);                                          // randomize
    Terminator = 0;
    Inp.pIB  = (float**)(ibufs);                                                // gets all, picks via indices
    Inp.pLB  = (float**)(lbufs);
    Inp.pIFV = &IFileVec;
    Inp.batch_size = bs;
    Inp.augmode = augmode;
    Inp.resize_width = wdth;
    Inp.resize_height = hght;
    Inp.label_size = lblsz;
    Inp.Nranks = Nranks;
    Inp.rank = rank;
    Inp.tbufcap = cap+2;                                                        // more free slots than rec cap!
    Inp.pFF = &this->FF;
    Inp.Nthr = Nthr;
    Inp.pTerminator = &Terminator;                                              // make accessible to threads

    pT = new pthread_t[Nthr];
    Nthreads = Nthr;
    Inps = new blc_LoadThrInput[Nthr];
    
    for (int j=0; j<Nthr; j++) {
      Inps[j] = Inp;
      Inps[j].trank = j;
      int errn;
      if (0!=(errn=pthread_create(&(pT[j]),0,&blc_ImageProducerWithBufs,&(Inps[j]))))
	fprintf(stderr," thread creation failed with error %d \n",errn);
    }

    fprintf(stderr," Threads created \n");
  } /* endmethod */

  void *Get(void) {                                                            // get pointer to batch
    return  (float *)blc_RawLoader::Get();
  }

  uint32_t GetWithBufs(void) { 
    return blc_RawLoader::GetWithBufs();
  }
};

#endif
