
#ifndef _RANDSRC_HPP_
#define _RANDSRC_HPP_


#include <stdint.h>

class sutl_RandomSrc {
#define sutl_RAND_MAX 0xFFFFFFFFU                                               ///< Maximum for possible values
  uint64_t ubase;
public:
  sutl_RandomSrc() {ubase = 479909;}                                            ///< Constructor sets default seed
  void Reset(void) {ubase = 479909;}                                            ///< Reset to default seed
  void SetSeed(uint64_t x) {ubase = x;}                                         ///< Set user specified seed

  uint64_t Rand(void) { 
    ubase = 1664525UL*ubase+1013904223UL;
    ubase &= sutl_RAND_MAX; 
    return ubase;
  }                                                                             ///< Get unsigned random number in 0..0xFFFFFFFF

  uint64_t Framerand(unsigned frame) { 
    return (frame*((uint64_t)Rand()))/(1+((uint64_t)sutl_RAND_MAX));
  }                                                                             ///< Number in [0,x<floor(frame)], frame < 2^31-1
};

#endif
