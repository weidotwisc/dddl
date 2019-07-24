import os
import pyblc
import torch
import torch.utils.data as data
import numpy as np
sync_mode = -1 # Wei, added 2019-06-12, default is dpt
DPT=-1 # it is actually DPT 
DDPT=-2 # distributed dpt
SINGLE=0 # single gpu, we may never run this 
SYNC=1  # PYBLC sync

Nranks=1
rank=0
gpuid=0
wdscr=[]
bsize=0
bhdld=0

def bld_descr(model):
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
    L = np.asarray(L,dtype=np.uint64)
    print(type(L))
    print(L)
    print("<<<<<<<<<<<<<<<<<<<<<")
    return L,sz
    
def flatten_and_bcast(net):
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
    global wdscr
    global bsize
    global bhdld
    pyblc.sncGatherBuffers(wdscr,bhdld)    
    pyblc.sncN2Allreduce(bhdld,int(bsize/4),0)
    pyblc.sncDistribBuffers(wdscr,bhdld)
    scale_parms(net,float(1.0/Nranks))

    


def init_mpi():
    global rank # sick python scoping
    global Nranks
    global gpuid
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
        
def finalize_mpi():
    pyblc.sncFinalizeMPI()
    
# return a sample list divided by _world_size of len size
# @_len total length 
def ret_sample_list(_len, epoch_id, _rank, _world_size):
    # step 1 
    x_arr = torch.randperm(_len).data.numpy()
    x_arr_float = x_arr.astype('float32')
    x_arr_float_ptr = pyblc.auxGetNPAptr(x_arr_float)
    pyblc.p2p_weiBcast(x_arr_float_ptr, len)
    x_arr = x_arr_float.astype('int64')
    partL = x_arr.tolist()
    _len_per_learner = (_len//_world_size) + 1
    _len_diff = _len_per_learner*_world_size-_len
    partL = partL + [partL[i] for i in range(_len_diff)]
    res = partL[_rank*_len_per_learner: (_rank+1)*_len_per_learner]
    return res

class SubsetSequentialSampler(data.sampler.Sampler):
    """
    Samples elements sequentially from a given list of indices.

    Arguments:
        indices (list): a list of indices
    """

    def __init__(self, indices):
        self.indices = indices
        
    def __iter__(self):
        return (self.indices[i] for i in range(len(self.indices)))

    def __len__(self):
        return len(self.indices)
