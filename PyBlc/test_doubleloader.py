
import time
import pyblc
import numpy as np

import matplotlib.pyplot as plt
from numpy import linalg as LA

bufcap = 4                  # buffer capacity per thread, total cap Nthr*bufcap
augment_mode = 7             # 0 is resize, bit0==1 mirror, bit2==1 rand-crop, bit3==1 norm
width = 244
height = 244
labelsize = 1001              # size of 1-hot vector for label
Nthr = 10
bsz  = 128
rank = 0
Nranks=1

np.set_printoptions(threshold=2000)

dataloader = pyblc.ldrInit(bufcap,"listfile.txt", augment_mode, width,height, labelsize,Nthr,bsz,rank,Nranks)

dataloader2 = pyblc.ldrInit(bufcap,"listvalfile.txt", augment_mode, width,height, labelsize,Nthr,bsz,rank,Nranks)

S = time.time()

for i in range(1,1000):
    pLbls,pImgs = pyblc.ldrNextbatch(dataloader)
    pLbls2,pImgs2 = pyblc.ldrNextbatch(dataloader2)
    time.sleep(0.1)
    # np.set_printoptions(threshold=np.nan)
    #print("Loader image returned as numpy array:")
    #print("Size: ",  pImgs[0].size)
    #print("Shape: "+str(pImgs.shape)+" "+str(pImgs2.shape))
    #print(">>>>>>>>>>>>>>>>")
    #print(pImgs[0])
    #print("================")
    # print(pLbls)
    # print("<<<<<<<<<<<<<<<<")

    if 1==0:
        pImgs = np.multiply(pImgs,255.0)
        plt.ion()
        plt.title("Loader")
        plt.imshow(pImgs[0].astype(np.uint8))
        plt.waitforbuttonpress(3)

    if (i%10==0):
        E = time.time()
        D = E-S
        print(" niter "+str(i)+" time "+str(D))
        S = time.time()

pyblc.ldrFinalize(dataloader)
