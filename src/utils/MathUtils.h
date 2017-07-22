/*
 * MathUtils.h
 *
 *  Created on: May 8, 2016
 *      Author: weiz
 */

#ifndef MATHUTILS_H_
#define MATHUTILS_H_
#include <stdlib.h>
#include <vector>
#include <chrono>
#include <thread>
#include <iostream>

#ifndef PPC64LE
extern "C" {
	#include <xmmintrin.h> /* SSE */
}
#endif
namespace dlcomm {

class MathUtils {
public:
	// a[i] = a[i] + b[i] , unroll loop, speedup via omp, s stands for single-precision
	static void s_vec_add_unroll_omp(float *a, float *b, size_t n);

	// use sse to add, building block for others
	static void s_vec_add_sse(float *a, float *b, size_t n);

	// a[i] = a[i] + b[i] , sse, speedup via omp
	static void s_vec_add_sse_omp(float *a, float *b, size_t n);

	// a[i] = a[i] + b[i] , sse, speedup via c++ thd
	static void s_vec_add_sse_thd(float *a, float *b, size_t n);

	static void s_vec_add_sse_stride(float *a, float *b, size_t strideSize, size_t end);
	// a[i] = a[i] + b[i] , sse, speedup via c++ thd, with caching aware
	static void s_vec_add_sse_thd_stride(float *a, float *b, size_t n);

	static void s_vec_add(float *a, float *b, size_t n);

	static void s_vec_div(float *a, float fac, size_t n);

	static void s_vec_mul(float *a, float fac, size_t n);

};




} /* namespace dlcomm */



#endif /* MATHUTILS_H_ */
