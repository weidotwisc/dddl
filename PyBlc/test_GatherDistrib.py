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


print("Preparing dev buffer of size "+str(sz))
bhdld = pyblc.sncPrepareCudaDevBuffer(sz)


a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))

pyblc.sncDistribFloatBuffers(L,bhdl,1.0)                          # spread host buf to dev bufs no scale
pyblc.sncGatherFloatBuffers(L,bhdld)                              # gather to big dev buf, basically memcpy

for j in range(0,10):
    S = time.time()
    pyblc.sncGatherFloatBuffers(L,bhdl)
    M = time.time()
    pyblc.sncDistribFloatBuffers(L,bhdl,1.1)
    E = time.time()
    D = E-S
    D2 = M-S
    print("host buf time for gather-distrib time "+str(D)+" just gather "+str(D2))
pyblc.sncGatherFloatBuffers(L,bhdl)
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))


pyblc.sncDistribFloatBuffers(L,bhdld,1.0)                          # spread dev buf to dev bufs no scale

for j in range(0,10):
    S = time.time()
    pyblc.sncGatherFloatBuffers(L,bhdld)
    M = time.time()
    pyblc.sncDistribFloatBuffers(L,bhdld,1.1)
    E = time.time()
    D = E-S
    D2 = M-S
    print("dev buf time for gather-distrib time "+str(D)+" just gather "+str(D2))


pyblc.sncGatherFloatBuffers(L,bhdl)                                # move back to host
a = pyblc.sncAccessFloatBuffer(bhdl,1)
b = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE/2)
c = pyblc.sncAccessFloatBuffer(bhdl,W_SIZE-1)
print("a: "+str(a)+" b: "+str(b)+" c: "+str(c))
