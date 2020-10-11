# test distributed data processing 


# define 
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
from speechdata import SubsetSequentialSampler
from speechdata import SpeechHDF5Dataset
from torch.autograd import Variable
import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')

# @param number_of_samples total samples in dataset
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
    my_idx_list = get_dddl_data_sampler_idxlist(num_of_samples, rank, world_size)
    # step 3 get sampler
    #print(my_idx_list)
    if(dddl.rank==0):
        print(data_file_name)
        print("rank {0} num_of_samples {1} len(idx_list) {2}".format(dddl.rank, num_of_samples, len(my_idx_list)))
    trnS = SubsetSequentialSampler(my_idx_list)
    # step 4 get data loader
    #trnLoader = DataLoader(trnD,batch_size=cfg.batchN,sampler=trnS,num_workers=3,pin_memory=True)
    #trnLoader = DataLoader(trnD,batch_size=cfg.batchN,shuffle=False,num_workers=4,pin_memory=False,collate_fn=collate,sampler=trnS)
    trnLoader = DataLoader(trnD,batch_size=cfg.batchN,num_workers=3,pin_memory=True,collate_fn=collate,sampler=trnS)
    return trnLoader
    

def reshape_lab(lab, lab_sizes):
    '''
    Input Variables:
    lab - 1D vector of concatenated labels
    lab_sizes - sizes of individual label sequences

    Output Variable:
    lab_reshaped - batch x (max seq_len + 1)

    0 (blank) at first index for each utt and
    for padding on the right
    '''
    batch_size = lab_sizes.size()[0]
    lab_reshaped = Variable(torch.zeros(batch_size,lab_sizes.data.max()+1).long())
    start_idx = 0
    for b in range(batch_size):
        end_idx = start_idx + lab_sizes.data[b]
        lab_reshaped.data[b,1:lab_sizes.data[b]+1] = lab.data[start_idx:end_idx]
        start_idx = end_idx

    return lab_reshaped


def collate(batch):
    batchN = len(batch)
    max_len = max([batch[i][0].shape[0] for i in range(batchN)]) # bc of random offsets
    dimN = batch[0][0].shape[1] 
    feats = torch.zeros(batchN, max_len, dimN)
    feat_sizes = torch.IntTensor(batchN)
    labL = []
    lab_sizes = torch.IntTensor(batchN)

    k = 0
    for b in batch:
        utt_len = b[0].shape[0]
        feats[k,0:utt_len,:].copy_(torch.Tensor(b[0]))
        feat_sizes[k] = utt_len
        lab = list(torch.from_numpy(np.copy(b[1])))
        lab_sizes[k] = len(lab)
        labL += lab
        k += 1

    return feats, labL, feat_sizes, lab_sizes

def epoch(source, args):
    print("weiz aboult to start epoch traiing")
    weiz_loader_idx = 0
    maxlen=0
    for fea, lab, fea_sizes, lab_sizes in source:
        weiz_loader_idx = weiz_loader_idx+1
        try:
            #print(weiz_loader_idx)
            fea = Variable(fea.cuda())
            lab = Variable(torch.IntTensor(lab).cuda())
            lab_sizes = Variable(lab_sizes.cuda())
            fea_sizes = Variable(fea_sizes.cuda())
            
            lab_reshaped = reshape_lab(lab, lab_sizes).cuda()
            batchsize = fea.data.size()[0] # weiz 2020-07-06, move it up here Q: feature size and lab size dont match ?
            maxlen = fea.data.size()[1]
            max_lablen = lab_reshaped.data.size()[1]
            comm = torch.tensor([maxlen,max_lablen]).cuda()
            
            # 2020-07-06 weiz 
            if(dddl.DDP == args.sync_mode):
                dist.all_reduce(comm, op=dist.ReduceOp.MAX)
            elif(dddl.SINGLE == args.sync_mode):
                pass
            elif(dddl.DP == args.sync_mode):
                print("TODO")
                sys.exit(1)
            else:
                pass
                #print("batch idx ", weiz_loader_idx)
                #print("DDDL mode dataloader line 284 TODO")
                #sys.exit(1)
            n_sub = int(comm[0].item()*comm[1].item()/cfg.max_prod)+1

            lab_reshaped = reshape_lab(lab, lab_sizes).cuda()
            
        except:
            print('CUDA Error, skipping batch', maxlen, max_lablen, n_sub)
            raise
    return 0.0

def train_one_epoch(args):
    trainData = os.path.join(args.data_path,cfg.trainData)  
    partL = list(range(args.partN))
    #random.shuffle(partL)
    #partL = [0]
    for partX in partL:
        #ctrainData = cache.cache(trainData+'.'+str(partX))
        #trnD = SpeechHDF5Dataset(ctrainData)
        #trnS = torch.utils.data.distributed.DistributedSampler(trnD,args.world_size,args.rank,shuffle=False)
        #trnLoader = DataLoader(trnD,batch_size=cfg.batchN,shuffle=False,num_workers=4,pin_memory=False,collate_fn=collate,sampler=trnS)
        trnLoader = get_dddl_data_loader(trainData+'.'+str(partX), dddl.rank, dddl.Nranks)
        trnLoss = epoch(trnLoader, args)
        if(dddl.rank == 0):
            print('epoch= %d part= %d train= %f' % (args.itr, partX, trnLoss))
        #cache.cleanup()

def get_parser():
    # handle command-line arguments
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--itr',default=0,type=int,help='iteration')
    parser.add_argument('--rank',default=0,type=int,help='rank')
    parser.add_argument('--world_size',default=1,type=int,help='world_size')
    parser.add_argument('--batch',default=cfg.batchN,type=int,help='batch size')
    parser.add_argument('--lr',default=cfg.lr,type=float,help='initial learning rate')
    parser.add_argument('--dropout',default=cfg.dropout,type=float,help='dropout rate')
    parser.add_argument('--emb_dropout',default=cfg.emb_dropout,type=float,help='embedding dropout rate')
    parser.add_argument('--wdropout',default=cfg.wdropout,type=float,help='weight dropout rate')
    parser.add_argument('--momentum',default=cfg.momentum,type=float,help='momentum')
    parser.add_argument('--log',default='INFO',type=str,help='logging level')
    parser.add_argument('--data_path',type=str)
    parser.add_argument('--param_path',type=str)
    parser.add_argument('--partN',default=30,type=int,
                    help='number of parts')
    parser.add_argument('--rand_batch',dest='rand_batch',action='store_true',help='randomize batch order')
    parser.add_argument('--anneal',default=10,type=int,
                    help='Iteration to begin annealing')
    parser.add_argument('--factor',default=math.sqrt(0.5),type=float,
                    help='annealing factor')
    parser.add_argument('--init_blstm',type=str,default=None,help='Pre-trained RNN-T')

    #  weiz 2020-07-02 start working on rnn-t, add sync mode, -1 is Distributed Data Parallel
    parser.add_argument('--sync_mode', type=int , default =dddl.DDP, help='-1:DDP;0:single;1:SYNC;2:dpsgd_adv;3:adpsgd')
    # end of weiz 2020-07-02 
    return parser

def main(args=None):
    """
    Main entry point for your project.
    Args:
        args : list
            A of arguments as if they were input in the command line. Leave it
            None to use sys.argv.
    """

    parser = get_parser()
    args = parser.parse_args(args)
    dddl.init(args.sync_mode)
    train_one_epoch(args)
    #train_one_epoch(args)
    #train_one_epoch(args)
    dddl.finalize()

if __name__ == '__main__':
    main()
