import torch
import cfg
import numpy as np
import pyblc
# step 1 init mpi
cfg.init_mpi()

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

# step 4 finalize mpi
cfg.finalize_mpi()




