import os
import pyblc
import torch
import numpy as np
sync_mode = -1 # Wei, added 2019-06-12, default is dpt
DPT=-1 # it is actually DPT 
DDPT=-2
SINGLE=0
SYNC=1 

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
        
def finalize():
    pyblc.sncBarrier()
    pyblc.sncFinalizeMPI()
# return a sample list of sz
# assume at this point, mpi is already initialized
# i assume a global file system and can store/read by all ranks
# this is the same mechanism i used for speech workload 
# def ret_sample_list(data_sz, epoch_id, _rank, _world_size):
#     if(_rank == 0):
#         randL  = torch.randperm(data_sz)
#         partFile = os.path.join(cfg.paramDir,'part.epoch%d'%(args.itr))
#     
#         with open(partFile,'wb') as partF:
#             pickle.dump(randL[beg:end],partF,pickle.HIGHEST_PROTOCOL)
#     pyblc.sncBarrier()
#     # PY_BLC
#     #c_side.py_mpi_barrier()
#     # end of PY_BLC
#     with open(partFile,'rb') as partF:
#         partL = pickle.load(partF)
#         totalSz = len(partL)
#         _sz = (totalSz//_world_size)+1 # sz per learner
#         szDiff = _sz*_world_size - totalSz
#         partL = partL + [partL[i] for i in range(szDiff)]
#         partLs = [partL[i*_sz:(i+1)*_sz] for i in range(_world_size)]
#         partL = partLs[_rank]
    
    

