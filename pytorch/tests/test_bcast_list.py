import torch
import cfg
import numpy as np
import pyblc
# step 1 init mpi


def test1():
    # step 2 init array to bcast
    len = 4
    x_arr = torch.randperm(len).data.numpy()
    if(cfg.rank == 0):
        print("rank 0 array")
        print(x_arr)
    x_arr_float = x_arr.astype('float32')
    x_arr_float_ptr = pyblc.auxGetNPAptr(x_arr_float)
    pyblc.p2p_weiBcast(x_arr_float_ptr, len)
    # step 3 print bcast results
    x_arr = x_arr_float.astype('int64')
    print('results')
    print(x_arr, "rank "+str(cfg.rank))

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

    

cfg.init_mpi()
len=10
res=ret_sample_list(len, 0, cfg.rank, cfg.Nranks)
print(cfg.rank, res)
cfg.finalize_mpi()




