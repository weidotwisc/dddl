import pyblc                                                                    # ULI
import os
pyblc.sncInitMPI("dummystring")
rank = pyblc.sncQRank()
Nranks = pyblc.sncQNranks()
if "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
    locrank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
    print("Setting device to "+str(locrank))
    gpuid = locrank
    print("setting cuda visible devices to "+str(gpuid))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpuid)
else:
    gpuid = 0

import sys
import time
import numpy as np

W_SIZE=1000000

L = []
sz = 0
for i in range(0,100):
    hdl = pyblc.sncPrepareCudaDevBuffer(4*W_SIZE)
    L.append(4*W_SIZE)
    L.append(hdl)
    sz += 4*W_SIZE
L = np.asarray(L,dtype=np.uint64)
print(L)


print("Preparing host buffer of size "+str(sz))
bhdl = pyblc.sncPrepareCudaHostBuffer(sz)
bhdl2 = pyblc.sncPrepareCudaHostBuffer(sz)


print("Preparing dev buffer of size "+str(sz))
bhdld = pyblc.sncPrepareCudaDevBuffer(sz)


a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))                   # host buffer is 'master', initialized

pyblc.sncDistribFloatBuffers(L,bhdl,1.0)                          # spread host buf to dev bufs no scale
pyblc.sncGatherFloatBuffers(L,bhdld)                              # gather to big dev buf, basically memcpy
# at this point host, dev and fragmented are the same


pyblc.sncBarrier()
##################### host allreduce multi 1 #############################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))                    # to check state

S = time.time()
pyblc.sncAllreducemulti(L,bhdl,1.1)                                # first allreduce multi, makes cublas
E = time.time()
D = E-S
print(" host allreduce multi 1 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

pyblc.sncBarrier()
##################### host allreduce multi 2 #############################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))                    # to check state

S = time.time()
pyblc.sncAllreducemulti(L,bhdl,1.1)                                
E = time.time()
D = E-S
print(" host allreduce multi 2 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncBarrier()
##################### dev allreduce multi 1 #############################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))                    # to check state

S = time.time()
pyblc.sncAllreducemulti(L,bhdld,1.1)                                
E = time.time()
D = E-S
print(" dev allreduce multi 1 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncBarrier()
##################### dev allreduce multi 2 #############################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))                    # to check state

S = time.time()
pyblc.sncAllreducemulti(L,bhdld,1.1)                                
E = time.time()
D = E-S
print(" dev allreduce multi 2 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))




pyblc.sncBarrier()
###################### host manual g/r/d 1 ########################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdl)                                
pyblc.sncAllreduce(bhdl,sz/4)
pyblc.sncDistribFloatBuffers(L,bhdl,1.1)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" host manual allreduce 1 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncBarrier()
###################### host manual g/r/d 2 ########################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdl)                                
pyblc.sncAllreduce(bhdl,sz/4)
pyblc.sncDistribFloatBuffers(L,bhdl,1.1)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" host manual allreduce 2 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))




pyblc.sncBarrier()
##############################################################################################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdld)                                
pyblc.sncDistribFloatBuffers(L,bhdld,1.1)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" manual scatter-gather dev buffer 1 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncBarrier()
##############################################################################################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdld)                                
pyblc.sncDistribFloatBuffers(L,bhdld,1.1)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" manual scatter-gather dev buffer 2 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncBarrier()
##############################################################################################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdld)                                
pyblc.sncDistribFloatBuffers(L,bhdld,1.1)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" manual scatter-gather dev buffer 3 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncBarrier()
##############################################################################################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdld)                                
pyblc.sncDistribFloatBuffers(L,bhdld,1.1)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" manual scatter-gather dev buffer 4 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))




pyblc.sncBarrier()
##############################################################################################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdl)                                
pyblc.sncDistribFloatBuffers(L,bhdl,1.)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" manual scatter-gather host buffer 1 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncBarrier()
##############################################################################################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdl)                                
pyblc.sncDistribFloatBuffers(L,bhdl,1.)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" manual scatter-gather host buffer 2 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncBarrier()
##############################################################################################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdl)                                
pyblc.sncDistribFloatBuffers(L,bhdl,1.)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" manual scatter-gather host buffer 3 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncBarrier()
##############################################################################################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdl)                                
pyblc.sncDistribFloatBuffers(L,bhdl,1.)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" manual scatter-gather host buffer 4 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))





pyblc.sncBarrier()
######################### dev manual g/r/d 1 ######################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdld)                                
pyblc.sncAllreduce(bhdld,sz/4)
pyblc.sncDistribFloatBuffers(L,bhdld,1.1)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" dev manual allreduce 1 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

pyblc.sncBarrier()
######################### dev manual g/r/d 2 ######################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncGatherFloatBuffers(L,bhdld)                                
pyblc.sncAllreduce(bhdld,sz/4)
pyblc.sncDistribFloatBuffers(L,bhdld,1.1)                           # manual allreduce-multi
E = time.time()
D = E-S
print(" dev manual allreduce 2 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))



pyblc.sncBarrier()
######################### dev decentralized 1 ######################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncSubmitreducemulti(L,bhdld,1.0)
E = time.time()
D = E-S
print(" dev submit allreduce 1 time "+str(D))
S = time.time()
pyblc.sncWaitreducemulti(bhdld)                                      # make sure background comp finished 
pyblc.sncRetrievereducemulti(L,bhdld,1.1)
E = time.time()
D = E-S
print(" dev wait+retrieve allreduce 1 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncBarrier()
######################### dev decentralized 2 ######################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncSubmitreducemulti(L,bhdld,1.0)
E = time.time()
D = E-S
print(" dev submit allreduce 2 time "+str(D))
S = time.time()
pyblc.sncWaitreducemulti(bhdld)                                      # make sure background comp finished 
pyblc.sncRetrievereducemulti(L,bhdld,1.1)
E = time.time()
D = E-S
print(" dev wait+retrieve allreduce 2 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))




pyblc.sncBarrier()
######################### dev decentralized 1 ######################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncSubmitreducemulti(L,bhdl,1.0)
E = time.time()
D = E-S
print(" host submit allreduce 1 time "+str(D))
S = time.time()
pyblc.sncWaitreducemulti(bhdl)                                      # make sure background comp finished 
pyblc.sncRetrievereducemulti(L,bhdl,1.1)
E = time.time()
D = E-S
print(" host wait+retrieve allreduce 1 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncBarrier()
######################### dev decentralized 2 ######################
pyblc.sncDistribFloatBuffers(L,bhdl2,1.0)                          # reset the fragmented buffers
pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

S = time.time()
pyblc.sncSubmitreducemulti(L,bhdl,1.0)
E = time.time()
D = E-S
print(" host submit allreduce 2 time "+str(D))
S = time.time()
pyblc.sncWaitreducemulti(bhdl)                                      # make sure background comp finished 
pyblc.sncRetrievereducemulti(L,bhdl,1.1)
E = time.time()
D = E-S
print(" host wait+retrieve allreduce 2 time "+str(D))

pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))



pyblc.sncFinalizeMPI()
