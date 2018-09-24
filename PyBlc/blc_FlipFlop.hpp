
#ifndef _BLC_FLIPFLOP_HPP_
#define _BLC_FLIPFLOP_HPP_

#include <stdint.h>
#include <unistd.h>

////////////////////////////////////////////////////////////////////////////////
// Single consumer handover of single value
////////////////////////////////////////////////////////////////////////////////
class blc_FlipFlop {
public:
  uint64_t val;

  blc_FlipFlop(void) { val=0;}                                                  // no value present
  
  bool tryadd(uint64_t V) {
    return __sync_bool_compare_and_swap (&val,0,V);                             // succeeds if val is 0
  }

  uint64_t get(void) { 
    uint64_t V;
    for (;;) { 
      __sync_synchronize();
      V=val;
      if (V!=0) {
	if (__sync_bool_compare_and_swap (&val,V,0))                            // returns once nonzero V was acquired
	  return V;
      }
      usleep(10);  
    }
  } /* endmethod */

  uint64_t tryget(void) { 
    uint64_t V;
    __sync_synchronize();
    V=val;
    if (V!=0) {
      if (__sync_bool_compare_and_swap (&val,V,0))                            // returns once nonzero V was acquired
	return V;
    }
    return 0;
  } /* endmethod */


};

#endif
