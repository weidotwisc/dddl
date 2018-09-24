
#define BLC_AUG_MIRROR                      0x1    
#define BLC_AUG_RANDCROPANDSCALE            0x2    
#define BLC_AUG_JUSTRESIZE                  0x8     // requires !0x2

#define BLC_AUG_COMMONMEAN                  0x4     // all channels x/255 - 0.45
#define BLC_AUG_CHLSPCMEAN                  0x10    // x/255 - [0.485,0.456,0.406]

#define BLC_AUG_NOIMGORDERRAND              0x20    // image processing order follows exactly file

