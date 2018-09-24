
#ifndef DATALOADER_IO_H_
#define DATALOADER_IO_H_

#include <iostream> 
#include <string>
#include <stdint.h>

#include "randsrc.hpp"

namespace cv { class Mat; }


using std::fstream;
using std::ios;
using std::make_pair;
//using std::iterator;
//using std::pair;
using std::string;
// using std::vector;

cv::Mat blcldr_ReadImageToCVMat(const string& filename,
				const int height, const int width,              // both >0, resize to that
				const bool is_color);                           // true->produce 3channel, otherwise 1 channel

cv::Mat blcldr_Transform(const cv::Mat& cv_img,
			 sutl_RandomSrc& rsrc,
			 uint64_t cr_width, uint64_t cr_height,
			 uint64_t augmode) ;



#endif   // DATALOADER_H_


