import os
import pyblc
import torch
import numpy as np
import sys
import random
DDP=-2
DPT=-1
SINGLE=0
SYNC=1
DPSGD=2
ADPSGD=3 
D1D=4
SYNC_MPI=5 # added on 2020-08-10, for nips rebuttal
sync_mode_id_maps={"ddp":DDP, "dpt":DPT, "single":SINGLE, "sync":SYNC, "dpsgd":DPSGD, "adpsgd":ADPSGD, "d1d":D1D, "sync_mpi":SYNC_MPI}
sync_mode=SINGLE

Nranks=1
rank=0
gpuid=0
wdscr=[]
bsize=0
bhdld=0
net_numel=0

def set_sync_mode_id(sync_mode_name):
    global sync_mode
    sync_mode=sync_mode_id_maps[sync_mode_name]

def bld_descr(model):
    global net_numel
    L = []
    sz = 0
    print(">>>>>>>>>>>>>>>>>>>>")
    # for name, param in model.state_dict().items():
    for param in model.parameters():
        # print("  ~ "+name)
        if param.requires_grad:
            L.append(4*torch.numel(param))
            L.append(param.data_ptr())
            sz += 4*torch.numel(param)
            net_numel += torch.numel(param)
    L = np.asarray(L,dtype=np.uint64)
    print(type(L))
    print(L)
    print("<<<<<<<<<<<<<<<<<<<<<")
    return L,sz
    
def flatten_and_bcast(net):
    if(blc_ignored(sync_mode)):
        return
    global wdscr
    global bsize
    global bhdld
    wdscr,bsize = bld_descr(net)
    print("Prep buf for number of bytes in parameters "+str(bsize))
    bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
    pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
    return wdscr,bsize,bhdld

def scale_parms(model,factor):
    # for name, param in model.state_dict().items():
    for param in model.parameters():
        if param.requires_grad:
            param.data.mul_(factor)
            
def allreduce(net):
    pyblc.sncGatherBuffers(wdscr,bhdld)    
    pyblc.sncN2Allreduce(bhdld,int(bsize/4),0)
    pyblc.sncDistribBuffers(wdscr,bhdld)
    scale_parms(net,float(1.0/Nranks))
    
def allreduce_mpi(net):
     pyblc.sncAllreducemulti(wdscr,bhdld,1.0/Nranks)
    
def dpsgd_adv_pull_weights(net):
    pyblc.p2p_syncAdvPullWeights(wdscr,bhdld)
    
def dpsgd_adv_push_weights(net):
    pyblc.p2p_syncAdvPushWeights(wdscr, bhdld)


# function that could be overriden, say if someone has a distributed data parallel table support, then we need to ignore 
# DDPT too
def blc_ignored(sync_mode):
    return (sync_mode == SINGLE or sync_mode == DPT)


def pull_weights(net):
    if(blc_ignored(sync_mode)):
        return
    if(sync_mode == DPSGD_ADV):
        pyblc.p2p_syncAdvPullWeights(wdscr, bhdld)
    elif(sync_mode == SYNC or sync_mode == SYNC_MPI):
        pass # sync doesn't need to pull weights
    elif(sync_mode == ADPSGD):
        pyblc.p2p_asyncPullWeights(wdscr,bhdld)
    else:
        print("SYNC_MODE ", sync_mode, "NOT SUPPORTED!")  # TODO
        sys.exit(1)

def push_weights(net):
    if(blc_ignored(sync_mode)):
        return
    if(sync_mode == DPSGD_ADV):
        pyblc.p2p_syncAdvPushWeights(wdscr, bhdld)
    elif(sync_mode == SYNC):
        allreduce(net)
    elif(sync_mode == SYNC_MPI):
        allreduce_mpi(net)
    elif(sync_mode == ADPSGD):
        pyblc.p2p_asyncPushWeights(wdscr, bhdld)
    else:
        print("SYNC_MODE ", sync_mode, "NOT SUPPORTED!")  # TODO
        sys.exit(1)
    


# def init(_sync_mode=SINGLE):
#     global sync_mode
#     global rank # sick python scoping
#     global Nranks
#     global gpuid
#     sync_mode = _sync_mode
#     print("sync_mode", sync_mode)
#     if(blc_ignored(sync_mode)):
#         return
#     print("init mpi ...")
#     pyblc.sncInitMPI("dummystring")
#     rank = pyblc.sncQRank()
#     Nranks = pyblc.sncQNranks()
#     print("Nranks in init_mpi ", Nranks)
#     if "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
#         locrank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
#         print("Setting device to "+str(locrank))
#         gpuid = locrank
#         # print("setting cuda visible devices to "+str(gpuid))
#         # os.environ["CUDA_VISIBLE_DEVICES"] = str(gpuid)
#         torch.cuda.set_device(gpuid)
#         print("torch device set to: "+str(torch.cuda.current_device()))
#         ## weiz 2019-12-23, to test!!! I didn't set the random seed and resnet works  fine, seems dataloader already uses different seed
#         torch.manual_seed(rank)
#         torch.cuda.manual_seed(rank)
#         np.random.seed(rank)
#         ## end of weiz 2019-12-23
        
def init(_sync_mode, rank_seed_mapping=lambda x:x):
    global sync_mode
    global rank # sick python scoping
    global Nranks
    global gpuid
    set_sync_mode_id(_sync_mode) # weiz 2020-11-28, set sync mode via name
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
        print("Setting device to "+str(locrank))
        gpuid = locrank
        # print("setting cuda visible devices to "+str(gpuid))
        # os.environ["CUDA_VISIBLE_DEVICES"] = str(gpuid)
        torch.cuda.set_device(gpuid)
        print("torch device set to: "+str(torch.cuda.current_device()))
        ## weiz 2019-12-23, to test!!! I didn't set the random seed and resnet works  fine, seems dataloader already uses different seed
        _seed = rank_seed_mapping(rank)
        torch.manual_seed(_seed)
        torch.cuda.manual_seed(_seed)
        np.random.seed(_seed)
        random.seed(_seed)
        ## end of weiz 2019-12-23
        
def barrier(): # added weiz 2020-04-27
    pyblc.sncBarrier()
        
def finalize():
    if(blc_ignored(sync_mode)):
        return
    pyblc.sncBarrier()
    pyblc.sncFinalizeMPI()

    
    

