/*
 * MathUtils.cpp
 *
 *  Created on: May 8, 2016
 *      Author: weiz
 */

#include "MathUtils.h"


namespace dlcomm {
void  MathUtils::s_vec_add_unroll_omp(float *a, float *b, size_t n){
	size_t i = 0;
		size_t unrollEnd = n - n %8;
#pragma omp parallel for
		for(i = 0; i < unrollEnd; i+=8){
				a[i]   += b[i];
				a[i+1] += b[i+1];
				a[i+2] += b[i+2];
				a[i+3] += b[i+3];
				a[i+4] += b[i+4];
				a[i+5] += b[i+5];
				a[i+6] += b[i+6];
				a[i+7] += b[i+7];
		}

		for(i = unrollEnd; i < n; ++i){
			a[i] += b[i];
		}
}


void MathUtils::s_vec_add_sse(float *a, float *b, size_t n){
#ifndef PPC64LE
  size_t i = 0;
	size_t loopEnd = n - n%4; // can only pack 4 floats in a register
	__m128 va, vb, vc;
	for (auto i=0; i < loopEnd; i+=4) {
		va = _mm_loadu_ps(a+i);
		vb = _mm_loadu_ps(b+i);
		vc = _mm_add_ps(va, vb);
		_mm_storeu_ps(a+i, vc);
	}
	for(i = loopEnd; i < n; ++i){
		a[i] += b[i];
	}
#endif
}

void MathUtils::s_vec_add_sse_omp(float *a, float *b, size_t n){
#ifndef PPC64LE
  size_t i = 0;
	size_t loopEnd = n - n%4; // can only pack 4 floats in a register
	__m128 va, vb, vc;
	#pragma omp parallel for
	for (auto i=0; i < loopEnd; i+=4) {
		va = _mm_loadu_ps(a+i);
		vb = _mm_loadu_ps(b+i);
		vc = _mm_add_ps(va, vb);
		_mm_storeu_ps(a+i, vc);
	}
	for(i = loopEnd; i < n; ++i){
		a[i] += b[i];
	}
#endif
}

void MathUtils::s_vec_add_sse_thd(float *a, float *b, size_t ArrSize){
  #ifndef PPC64LE
	int numThreads = 4;
	std::vector<std::thread> ts;
	size_t avgthdRegionSz = ArrSize / numThreads;
	size_t lastThdRegionSz = ArrSize - avgthdRegionSz * (numThreads -1);
	for (auto i = 0; i < numThreads; i++) {
		if(i < numThreads - 1){
			ts.push_back(std::thread(s_vec_add_sse, a + i*avgthdRegionSz,
				b + i*avgthdRegionSz, avgthdRegionSz));
		}else{ // the last thd
			ts.push_back(std::thread(s_vec_add_sse, a + i*avgthdRegionSz, b+i*avgthdRegionSz, lastThdRegionSz));
		}

	}
	for (auto i = 0; i < numThreads; i++)
		ts[i].join();
#endif
}

void MathUtils::s_vec_add_sse_stride(float *a, float *b, size_t strideSize, size_t end){
#ifndef PPC64LE
	__m128 va, vb, vc;
	for (auto i=0; i < end; i+=strideSize) {
		va = _mm_loadu_ps(a+i);
		vb = _mm_loadu_ps(b+i);
		vc = _mm_add_ps(va, vb);
		_mm_storeu_ps(a+i, vc);
	}
#endif

}

void MathUtils::s_vec_add_sse_thd_stride(float *a, float *b, size_t arrSize){
  #ifndef PPC64LE
	int numThreads = 4;
	int sseInstsPerWindow = 4;
	size_t strideSize = numThreads * sseInstsPerWindow;
	size_t end = arrSize - arrSize % strideSize;
	// step 1 use sse and threading to process most of the data
	std::vector<std::thread> ts;

	for (auto i = 0; i < numThreads; i++) {
		ts.push_back(std::thread(s_vec_add_sse_stride, a + i*sseInstsPerWindow,
				b + i*sseInstsPerWindow, strideSize, end));
	}
	for (auto i = 0; i < numThreads; i++){
		ts[i].join();
	}
	// step 2 finish the rest data
	for(size_t j = end; j < arrSize; j++){
		a[j] += b[j];
	}
  #endif
}

void MathUtils:: s_vec_add(float *dst, float *src, size_t n){
    	 MathUtils::s_vec_add_unroll_omp(dst, src, n);
}

void MathUtils::s_vec_div(float *a, float fac, size_t n){
	size_t i = 0;
		size_t unrollEnd = n - n %8;
#pragma omp parallel for
		for(i = 0; i < unrollEnd; i+=8){
				a[i]   /= fac;
				a[i+1] /= fac;
				a[i+2] /= fac;
				a[i+3] /= fac;
				a[i+4] /= fac;
				a[i+5] /= fac;
				a[i+6] /= fac;
				a[i+7] /= fac;
		}

		for(i = unrollEnd; i < n; ++i){
			a[i] /= fac;
		}


}

void MathUtils::s_vec_mul(float *a, float multiplier, size_t n){
	size_t i = 0;
		size_t unrollEnd = n - n %8;
#pragma omp parallel for
		for(i = 0; i < unrollEnd; i+=8){
				a[i]   *= multiplier;
				a[i+1] *= multiplier;
				a[i+2] *= multiplier;
				a[i+3] *= multiplier;
				a[i+4] *= multiplier;
				a[i+5] *= multiplier;
				a[i+6] *= multiplier;
				a[i+7] *= multiplier;
		}

		for(i = unrollEnd; i < n; ++i){
			a[i] *= multiplier;
		}


}


} /* namespace shmnlc */
