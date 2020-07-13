
#include <fcntl.h>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/highgui/highgui_c.h>
#include <opencv2/imgproc/imgproc.hpp>

#include <stdio.h>
#include <stdint.h>

#include <algorithm>
#include <fstream> 
#include <iostream>
#include <string>
#include <vector>

#include "customdataloader.hpp"
#include "blc_augmode.h"



cv::Mat blcldr_ReadImageToCVMat(const string& filename,
				const int height, const int width,              // if >0, resize after load
				const bool is_color) {
  cv::Mat cv_img;
#ifndef DF48
  int cv_read_flag = (is_color ? CV_LOAD_IMAGE_COLOR :
    CV_LOAD_IMAGE_GRAYSCALE);
  cv::Mat cv_img_origin = cv::imread(filename, cv_read_flag);
#else
  int cv_read_flag = (is_color ? cv::IMREAD_COLOR :
		    cv::IMREAD_GRAYSCALE);
  cv::Mat cv_img_origin = cv::imread(filename, cv_read_flag);
#endif
  if (!cv_img_origin.data) {
    std::cerr << "Could not open or find file " << filename << "\n";
    return cv_img_origin;
  }
  if (height > 0 && width > 0) {
    cv::resize(cv_img_origin, cv_img, cv::Size(width, height));
  } else {
    cv_img = cv_img_origin;
  }
  return cv_img;
}




cv::Mat blcldr_Transform(const cv::Mat& cv_img,
			 sutl_RandomSrc& rsrc,
			 uint64_t cr_width, uint64_t cr_height,
			 uint64_t augmode) {
  
  const int img_channels = cv_img.channels();                                   // input image
  const int img_height = cv_img.rows;
  const int img_width = cv_img.cols;
    
  int h_off = 0;
  int w_off = 0;  
  cv::Mat cv_cropped_img, cv_tmp_img;    
  if (augmode&BLC_AUG_MIRROR && rsrc.Framerand(2000)>1000 )                     // mirror 50/50
    cv::flip(cv_img, cv_cropped_img,1); 
  else
    cv_cropped_img = cv_img;                                                    // does not make copy!

  if ((uint64_t)(cv_cropped_img.dataend-cv_cropped_img.datastart)
      !=img_channels*img_height*img_width) {
    fprintf(stderr,"STOP: image meta not matching expecations 1\n");
    abort();
  }

  if (augmode&BLC_AUG_RANDCROPANDSCALE)  {                                      // random crop and scale
    int w = rsrc.Framerand(1000)*(0.5*img_width)/1000.0+0.5*img_width;          // area between 25% and 100%
    int h = ((3000.0*w)/4.0 + rsrc.Framerand(1000)*(0.5*w))/1000.0;             // aspect ratio 3/4 to 4/3
    if (w>img_width) w=img_width;
    if (h>img_height) h=img_height;  
    h_off = rsrc.Framerand(img_height - h + 1);                                 // move the crop around, e.g. 224 within 244
    w_off = rsrc.Framerand(img_width - w + 1);
    cv::Rect roi(w_off, h_off, w, h);
    cv_tmp_img = cv_cropped_img(roi);

    //fprintf(stderr,"ULI: %d, %d cropped to off %d, %d; sz %d, %d\n",img_width,img_height,w_off,h_off,w,h);
    cv::Size cv_crop_upsize(cr_width, cr_height);
    cv::resize(cv_tmp_img, cv_cropped_img, cv_crop_upsize, 0, 0, cv::INTER_CUBIC);
    if ((uint64_t)(cv_cropped_img.dataend-cv_cropped_img.datastart)
	!=3*cr_width*cr_height) {
      fprintf(stderr,"STOP: image meta not matching expecations 3\n");
      abort();
    }
  } 
  else if (augmode&BLC_AUG_JUSTRESIZE) { 
    cv_tmp_img = cv_cropped_img;
    cv::Size cv_crop_upsize(cr_width, cr_height);
    cv::resize(cv_tmp_img, cv_cropped_img, cv_crop_upsize, 0, 0, cv::INTER_CUBIC);
    if ((uint64_t)(cv_cropped_img.dataend-cv_cropped_img.datastart)
	!=3*cr_width*cr_height) {
      fprintf(stderr,"STOP: image meta not matching expecations 4\n");
      abort();
    }
  }
  else {                                                                      // center crop from 256,256
    cv_tmp_img = cv_cropped_img;                                              // slightly better acc on imgnet 1k
    int uw = 1.2*cr_width;
    int uh = 1.2*cr_height;
    cv::Size cv_crop_upsize(uw,uw);
    cv::resize(cv_tmp_img, cv_cropped_img, cv_crop_upsize, 0, 0, cv::INTER_CUBIC);
    w_off = (uw-cr_width)/2;
    h_off = (uw-cr_height)/2;
    cv::Rect roi(w_off, h_off, cr_width, cr_height);
    cv_tmp_img = cv_cropped_img(roi);
    cv_cropped_img = cv_tmp_img.clone();
    if ((uint64_t)(cv_cropped_img.dataend-cv_cropped_img.datastart)
	!=3*cr_width*cr_height) {
      fprintf(stderr,"STOP: image meta not matching expecations 4\n");
      abort();
    }
  }
  
  return cv_cropped_img;                                                        // should never be reached
} /* endfunction */

