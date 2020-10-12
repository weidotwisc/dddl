import argparse
import pyblc
import dddl
import cfg
import h5py
import logging
import math
import os
import numpy as np
import sys
import random
import time
from collections import OrderedDict
import torch
from torch.utils.data import DataLoader
from speechdata import scramble
from speechdata import SubsetSequentialSampler
from speechdata import SpeechHDF5Dataset
from torch.autograd import Variable
import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')
#@param number_of_samples total samples in dataset
# @param world_size, rank
#@return a data sampler used for that rank 
def get_dddl_data_sampler_idxlist(num_of_samples, rank, world_size):
    num_of_samples_round_up_per_learner = num_of_samples // world_size + 1
    my_idx_list = [(i*world_size+rank)%num_of_samples for i in range(num_of_samples_round_up_per_learner)]
    return my_idx_list

def get_dddl_data_loader(data_file_name, rank, world_size):
    # step 1 get dataset
    print(data_file_name)
    trnD = SpeechHDF5Dataset(data_file_name)
    # step 2 get idx list
    num_of_samples=len(trnD)
    print("num_of_samples ", num_of_samples)
    my_idx_list = get_dddl_data_sampler_idxlist(num_of_samples, rank, world_size)
    # step 3 get sampler
    #print(my_idx_list)
    trnS = SubsetSequentialSampler(my_idx_list)
    # step 4 get data loader
    #trnLoader = DataLoader(trnD,batch_size=cfg.batchN,sampler=trnS,num_workers=3,pin_memory=True)
    #trnLoader = DataLoader(trnD,batch_size=cfg.batchN,shuffle=False,num_workers=4,pin_memory=False,collate_fn=collate,sampler=trnS)
    trnLoader = DataLoader(trnD,batch_size=cfg.batchN,num_workers=3,pin_memory=True,collate_fn=collate,sampler=trnS)
    return trnLoader