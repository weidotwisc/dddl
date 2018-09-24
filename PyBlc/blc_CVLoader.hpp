

#include <string>
#include <fstream>
#include <iostream>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/highgui/highgui_c.h>
#include <opencv2/imgproc/imgproc.hpp>

#include "customdataloader.hpp"
#include "blc_augmode.h"

////////////////////////////////////////////////////////////////////////////////
class blc_CVLoader { 
  uint64_t batch_size, resize_height, resize_width, label_size, aug_mode;
  std::vector<std::pair<std::string, int> >::iterator it;
  std::vector<std::pair<std::string, int> > subImFVec;
  sutl_RandomSrc rsrc;                                                          // random source for this loader, so that reproducible
public:
  blc_CVLoader(std::vector<std::pair<std::string, int> > & imageFilesVec, 
	       uint64_t _batch_size, 
	       uint64_t _resize_height, uint64_t _resize_width, 
	       uint64_t _label_size,
	       uint64_t _aug_mode,
	       uint64_t rank, uint64_t Nranks, uint64_t trank, uint64_t Nthr) { 
    
    uint64_t Nloaders = Nranks*Nthr;
    uint64_t lid = rank*Nthr+trank;
    batch_size = _batch_size; 
    resize_height = _resize_height; 
    resize_width = _resize_width; 
    label_size = _label_size;
    aug_mode = _aug_mode;
    
    int cnt=0;
    for ( it = imageFilesVec.begin(); it != imageFilesVec.end();it++) {
      if (cnt%Nloaders==lid) {                                                  // restrict to fixed fraction of data
	subImFVec.push_back(*it);
      }
      cnt++;
    }
    fprintf(stderr,"Rank %ld Trank %ld lid %ld Nloaders %ld sublist size %lu \n", rank,trank,lid,Nloaders,subImFVec.size());
    it = subImFVec.begin();                  
    cv::setNumThreads(0);                                                       // on Ubuntu default is 140 threads, wastes CPU
  } /* endconstructor */

  long QBatchBufBytes(void) {
    return 5*sizeof(uint32_t)                                                   // meta data
      +batch_size*(label_size*sizeof(float)                                     // 1-hot vectors, float for TF
		   +3*sizeof(float)*resize_height*resize_width);                // image tensors
					                                              
  }


  cv::Mat PrepareImage(const char *tmpstr,uint64_t isz) {                       // filename, return image
      cv::Mat cv_img = blcldr_ReadImageToCVMat(tmpstr, 0,0, true);              // read image 'as is', into 3 chnls
      if (!cv_img.data) {
	fprintf(stderr, "ERROR: Failed loading data file %s", tmpstr);
	abort();
      }
      cv::cvtColor(cv_img, cv_img, CV_BGR2RGB);                                 // opencv uses BGR, we need RGB

      cv::Mat cv_transformed_img = blcldr_Transform(cv_img,rsrc,
						    resize_width,resize_height,
						    aug_mode);
      if ((uint64_t)(cv_transformed_img.dataend-cv_transformed_img.datastart)!=isz) {
	fprintf(stderr,": Transform corrupt for file file %s \n",tmpstr);
	abort();
      }

      cv::Mat cv_normed_img;
      if (aug_mode&BLC_AUG_COMMONMEAN) 
	cv_transformed_img.convertTo(cv_normed_img, CV_32FC3, 1.0/(255.0),-0.45); // approx mean across channels
      else if (aug_mode&BLC_AUG_CHLSPCMEAN) {
	std::vector<cv::Mat> rgbChannels(3);
	cv::split(cv_transformed_img, rgbChannels);
	std::vector<cv::Mat> nrmChnls(3);
	rgbChannels[0].convertTo(nrmChnls[0], CV_32FC3, 1.0/(255.0),-0.485);
	rgbChannels[1].convertTo(nrmChnls[1], CV_32FC3, 1.0/(255.0),-0.456);
	rgbChannels[2].convertTo(nrmChnls[2], CV_32FC3, 1.0/(255.0),-0.406);
	cv::merge(nrmChnls,cv_normed_img);
      }
      else 
	cv_transformed_img.convertTo(cv_normed_img, CV_32FC3, 1.0/(255.0),0.0);  // no norming, just map to 0-1

      // #define U_DEBUG
#ifdef U_DEBUG
      cv::imshow("Normed", cv_normed_img);
      cv::waitKey(0);
#endif
      if ((uint64_t)(cv_normed_img.dataend-cv_normed_img.datastart)!=4*isz) {
	fprintf(stderr,": ERROR Normed image corrupt for file file %s \n",tmpstr);
	abort();
      }
      return cv_normed_img;
  }

  void CopyNextBatchImagesandLabels(float *pI,float *pL) { 
    uint64_t isz = resize_height*resize_width*3;                                // number of values in 3d tensor
    uint64_t offset = 0;
    for (long bc = 0; bc<batch_size; bc++) { 
      const char *tmpstr = (*it).first.c_str();
      uint32_t label = (*it).second;

      memset(pL+bc*label_size,0,4*label_size);                                  // set 1-hot to 0
      pL[bc*label_size+label]=1.0;                                              // and set the label
      
      cv::Mat cv_normed_img = PrepareImage(tmpstr,isz);
      char *pT = (char *)pI;
      memcpy(pT+offset,cv_normed_img.datastart,4*isz); 
      offset+=4*isz;
      it++;
      if ( it == subImFVec.end()) {
	it = subImFVec.begin();                                                             
      }
    }
  }


  void CopyNextBatch(void *ptr) { 
    uint32_t *pC = (uint32_t *)ptr;                                             // ptr to buffer of size QBatchBufBytes
    uint64_t pos=0;
    pC[pos++] = batch_size;
    pC[pos++] = resize_height;
    pC[pos++] = resize_width;
    pC[pos++] = 3;                                                              // channels
    pC[pos++] = label_size;
    uint64_t isz = resize_height*resize_width*3;                                // number of values in 3d tensor
    uint64_t offset = 5*4+batch_size*sizeof(float)*label_size;                  // start of sequence of tensors

    for (long bc = 0; bc<batch_size; bc++) { 
      const char *tmpstr = (*it).first.c_str();
      uint32_t label = (*it).second;

      memset(pC+5+bc*label_size,0,4*label_size);                                // set 1-hot to 0
      ((float*)pC)[5+bc*label_size+label]=1.0;                                  // and set the label

      cv::Mat cv_normed_img = PrepareImage(tmpstr,isz);
      char *pT = (char *)pC;
      memcpy(pT+offset,cv_normed_img.datastart,4*isz); 
      offset+=4*isz;
      it++;
      if ( it == subImFVec.end()) {
	it = subImFVec.begin();                                                             
      }
    } /* endfor */
    //    fprintf(stderr,"============ sender batch end ===============\n");
  }

};
