from genericpath import getsize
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
SYNC_GRAD=6 # added on 2022-04-29, for CodeNet Adam optimizer
sync_mode_id_maps={"ddp":DDP, "dpt":DPT, "single":SINGLE, "sync":SYNC, "dpsgd":DPSGD, "adpsgd":ADPSGD, "d1d":D1D, "sync_mpi":SYNC_MPI,
"sync_grad":SYNC_GRAD}
sync_mode=SINGLE

Nranks=1
rank=0
gpuid=0
wdscr=[]
bsize=0
bhdld=0
net_numel=0

grad_wdscr=[]
grad_bsize=0
grad_bhdld=0
grad_numel=0 # weiz 2022-04-29, add support for allreduce over gradients
first_call_to_grad_flag=True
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

# weiz 2022-04-29, finally we are going to bite the bullet, and implement an allreduce over gradients
def bld_grad_descr(model):
    global grad_numel
    L = []
    sz = 0
    print(">>>>>>>>>>>>>>>>>>>>")
    for param in model.parameters():
        if param.requires_grad and param.grad is not None:
            L.append(4*torch.numel(param.grad))
            L.append(param.grad.data_ptr())
            sz += 4*torch.numel(param.grad)
            grad_numel += torch.numel(param.grad)
    L = np.asarray(L,dtype=np.uint64)
    assert(grad_numel == net_numel)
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


# weiz 2022-04-29
def flatten_grad(net):
    if(blc_ignored(sync_mode)):
        return
    global grad_wdscr
    global grad_bsize
    global grad_bhdld
    grad_wdscr,grad_bsize = bld_grad_descr(net)
    print("Prep buf for number of bytes in gradients "+str(grad_bsize))
    grad_bhdld = pyblc.sncPrepareCudaDevBuffer(grad_bsize)
    #pyblc.sncBroadcastmulti(grad_wdscr,grad_bhdld,1.0)
    return grad_wdscr,grad_bsize,grad_bhdld

# weiz 2022-05-02
def scale_grads(model,factor):
    # for name, param in model.state_dict().items():
    for param in model.parameters():
        if param.requires_grad:
            param.grad.data.mul_(factor)

# weiz 2022-04-29
def allreduce_grad(net):
    global first_call_to_grad_flag
    if(first_call_to_grad_flag):
        flatten_grad(net)
        first_call_to_grad_flag = False
    pyblc.sncGatherBuffers(grad_wdscr,grad_bhdld)    
    pyblc.sncN2Allreduce(grad_bhdld,int(grad_bsize/4),0)
    pyblc.sncDistribBuffers(grad_wdscr,grad_bhdld)
    scale_grads(net,float(1.0/Nranks))
    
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
    if(sync_mode == DPSGD):
        pyblc.p2p_syncAdvPullWeights(wdscr, bhdld)
    elif(sync_mode == SYNC or sync_mode == SYNC_MPI):
        pass # sync doesn't need to pull weights
    elif(sync_mode == ADPSGD):
        pyblc.p2p_asyncPullWeights(wdscr,bhdld)
    elif(sync_mode == SYNC_GRAD): # weiz 2022-05-02
        allreduce_grad(net)
    else:
        print("SYNC_MODE ", sync_mode, "NOT SUPPORTED!")  # TODO
        sys.exit(1)

def push_weights(net):
    if(blc_ignored(sync_mode)):
        return
    if(sync_mode == DPSGD):
        pyblc.p2p_syncAdvPushWeights(wdscr, bhdld)
    elif(sync_mode == SYNC):
        allreduce(net)
    elif(sync_mode == SYNC_MPI):
        allreduce_mpi(net)
    elif(sync_mode == ADPSGD):
        pyblc.p2p_asyncPushWeights(wdscr, bhdld)
    elif(sync_mode == SYNC_GRAD): # weiz 2022-05-02, when allreduce over gradients, the push_weights is no-op 
        pass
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

    
    

