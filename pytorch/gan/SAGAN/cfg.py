import os
import pyblc
import torch
import numpy as np
import sys
import random
#DPT=-1 # it is actually DPT 
#DDPT=-2
SINGLE=0
DPT=1
SYNC=2
DPSGD_ADV=3
ADPSGD=4
sync_mode = SINGLE #

Nranks=1
rank=0
gpuid=0
wdscr=[]
bsize=0
bhdld=0

def blc_ignored(sync_mode):
    return (sync_mode == SINGLE or sync_mode == DPT)

## combine two models in one big map
def bld_descr(gen_model, disc_model):
    L = []
    sz = 0
    print(">>>>>>>>>>>>>>>>>>>>")
    # for name, param in model.state_dict().items():
    for param in gen_model.parameters():
        # print("  ~ "+name)
        if param.requires_grad:
            L.append(4*torch.numel(param))
            L.append(param.data_ptr())
            sz += 4*torch.numel(param)
    for param in disc_model.parameters():
        # print("  ~ "+name)
        if param.requires_grad:
            L.append(4*torch.numel(param))
            L.append(param.data_ptr())
            sz += 4*torch.numel(param)
    L = np.asarray(L,dtype=np.uint64)
    print(type(L))
    print(L)
    print("<<<<<<<<<<<<<<<<<<<<<")
    return L,sz
    
def flatten_and_bcast(gen_net, disc_net):
    if(blc_ignored(sync_mode)):
        return
    global wdscr
    global bsize
    global bhdld
    wdscr,bsize = bld_descr(gen_net, disc_net)
    print("Prep buf for number of bytes in parameters "+str(bsize))
    bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
    pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
    return wdscr,bsize,bhdld

def scale_parms(model,factor):
    # for name, param in model.state_dict().items():
    for param in model.parameters():
        if param.requires_grad or True: # weiz 2019-08-18, because other places have set requires_grad to false so that they could do simulatenous sgd
            param.data.mul_(factor)
            
def allreduce(gen_net, disc_net):
    global wdscr
    global bsize
    global bhdld
    pyblc.sncGatherBuffers(wdscr,bhdld)    
    pyblc.sncN2Allreduce(bhdld,int(bsize/4),0)
    pyblc.sncDistribBuffers(wdscr,bhdld)
    scale_parms(gen_net,float(1.0/Nranks))
    scale_parms(disc_net,float(1.0/Nranks))


def pull_weights(gen_net, disc_net):
    if(blc_ignored(sync_mode)):
        return
    if(sync_mode == DPSGD_ADV):
        pyblc.p2p_syncAdvPullWeights(wdscr, bhdld)
    elif(sync_mode == SYNC):
        pass # sync doesn't need to pull weights
    else:
        print("SYNC_MODE ", sync_mode, "NOT SUPPORTED!")  # TODO
        sys.exit(1)

def push_weights(gen_net, disc_net):
    if(blc_ignored(sync_mode)):
        return
    if(sync_mode == DPSGD_ADV):
        pyblc.p2p_syncAdvPushWeights(wdscr, bhdld)
    elif(sync_mode == SYNC):
        allreduce(gen_net, disc_net)
    else:
        print("SYNC_MODE ", sync_mode, "NOT SUPPORTED!")  # TODO
        sys.exit(1)


def init(_sync_mode=DPT):
    global rank # sick python scoping
    global Nranks
    global gpuid
    global sync_mode
    sync_mode = _sync_mode
    print("sync_mode", sync_mode)
    if(blc_ignored(sync_mode)):
        return
    print("init mpi ...")
    pyblc.sncInitMPI("dummystring")
    rank = pyblc.sncQRank()
    Nranks = pyblc.sncQNranks()
    print("Nranks in init_mpi ", Nranks)
    if "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
        locrank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
        #print("Setting device to "+str(locrank))
        gpuid = locrank
        # print("setting cuda visible devices to "+str(gpuid))
        # os.environ["CUDA_VISIBLE_DEVICES"] = str(gpuid)
        torch.cuda.set_device(gpuid)
        print("torch device set to: "+str(torch.cuda.current_device()))
        random.seed(rank)
        torch.manual_seed(rank)
        torch.cuda.manual_seed(rank)
        np.random.seed(rank)
        
def finalize():
    if(blc_ignored(sync_mode)):
        return
    pyblc.sncBarrier()
    pyblc.sncFinalizeMPI()
    

