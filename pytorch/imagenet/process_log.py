#! ~/anaconda3/envs/pyt1.3.1/bin/python
import sys
import numpy as np
def main(log_fn):
    x=np.loadtxt(log_fn)
    x.sort()
    z=[x.min(axis=1), x.mean(axis=1), x.max(axis=1)]
    zz=np.array(z)
    zz=zz.transpose()
    np.savetxt('acc.log', zz, fmt='%3.3f', newline='\n', delimiter='\t')
    
if __name__=="__main__": 
    main(sys.argv[1]) 
