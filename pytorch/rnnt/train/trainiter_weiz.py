"""Bidirectional RNN acoustic model SGD training"""

import argparse
import cfg
import h5py
import logging
import math
import os
import numpy as np
import sys
import random
import tmpcache
import time
from collections import OrderedDict

import torch
import tempfile
import torch.distributed as dist
import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.autograd import Variable
from speechdata import SubsetSequentialSampler
from speechdata import SpeechHDF5Dataset
import model_rnnt
# weiz 2020-07-02
import dddl
#end of weiz 2020-07-02
import pyblc
import weiz_dataloader # weiz 2020-07-28
import sys
import traceback
# global variables
args=None
logger=None
rnn=None
optimizer=None

# get parser
def get_parser():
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
    parser.add_argument('--max_prod', type=int, default=cfg.max_prod, help='knobs to decrease memory footprint')
    # end of weiz 2020-07-02 
    return parser

def parse():
    global args
    parser = get_parser()
    args = parser.parse_args(args)
    cfg.max_prod = args.max_prod
    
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



def arrange_cfg():
    # configuration modifier
    cfg.batchN   = args.batch
    cfg.dropout  = args.dropout
    cfg.emb_dropout  = args.emb_dropout
    cfg.wdropout  = args.wdropout
    cfg.momentum = args.momentum
    if cfg.momentum == 0.0:
        cfg.nesterov = False
    # scale down learning rate based on momentum (aim for same steady-state)
    cfg.lr       = args.lr * (1.0 - cfg.momentum)
    cfg.paramDir = args.param_path
    cfg.paramDir = os.path.join(cfg.paramDir,str(args.lr))

def create_params_dirs():
    # output directory
    try:
        if(0 == dddl.rank): # weiz 2020-07-02
            os.makedirs(cfg.paramDir)
    except:
        if not os.path.isdir(cfg.paramDir):
            raise

def arrange_loggers():
    global logger
    # configure event logging
    fmt = '%(asctime)s - %(levelname)-8s - %(name)-8s - %(message)s'
    numeric_level = getattr(logging, args.log.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError('Invalid log level: %s' % args.log)
    logging.basicConfig(format=fmt,level=numeric_level,stream=sys.stdout)
    logger = logging.getLogger('trainiter_weiz.py')

def init_model():
    global rnn
    # initialize the model
    logger.debug('Initializing model')
    logger.debug('CUDNN OK? %s' % (torch.backends.cudnn.is_acceptable(torch.cuda.FloatTensor(1))))
    logger.debug('CUDNN-VERSION= %d' % (torch.backends.cudnn.version()))
    # Large model support
    #torch.cuda.set_enabled_lms(True)
    rnn = model_rnnt.RNNTModel(cfg.type_,cfg.inDim,cfg.rnnDepth_tr,cfg.rnnHid_tr,cfg.bidir_tr,
                            cfg.projDim_in_pr,cfg.rnnDepth_pr,cfg.rnnHid_pr,cfg.bidir_pr,cfg.projDim_joint,
                            cfg.outDim,batch_size=cfg.batchN,clip=cfg.clip,dropout=cfg.dropout,emb_dropout=cfg.emb_dropout,wdropout=cfg.wdropout,initscale=cfg.initscale)
    print("weiz rnn is created")
    if args.init_blstm is not None:
        logger.debug('Loading init_blstm: %s' % args.init_blstm)
        #rnn.rnn_tr.module.load_state_dict(torch.load(args.init_blstm, map_location=lambda storage, loc: storage))
        new_state_dict = OrderedDict()
        old_state_dict = torch.load(args.init_blstm, map_location=lambda storage, loc: storage)
        for k in old_state_dict: 
            k_new = k
            if "weight_hh" in k:
                k_new += "_raw"
            new_state_dict[k_new] = old_state_dict[k]
        rnn.rnn_tr.module.load_state_dict(new_state_dict)
    rnn.cuda()
    print(rnn)

    # weiz 2020-07-06, we only let rank 0 to save the model and optimizer state, and all the other learners will just load
    # the chkpts saved by learner 0, this is the same way as in hybrid model
    if args.itr != 0:
        ckpt = args.itr
        logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.rnn'%(ckpt))))
        rnn.load_state_dict(torch.load(os.path.join(cfg.paramDir,'%d.rnn'%(ckpt))))
    

def init_optimizer():
    global optimizer
    # initialize the optimizer and loss, with annealing
    logger.debug('Initializing optimizer')
    optimizer = optim.SGD(rnn.parameters(),cfg.lr,cfg.momentum,
                          cfg.dampening,cfg.weight_decay,cfg.nesterov)

    # weiz 2020-07-06 all learners  load optimizer state from learner 0 chkpts, same as in hybrid model
    if args.itr != 0:
        ckpt = args.itr
        logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.opt'%(ckpt))))
        optimizer.load_state_dict(torch.load(os.path.join(cfg.paramDir,'%d.opt'%(ckpt))))

    if args.itr >= args.anneal:
        optimizer.param_groups[0]['lr'] *= args.factor

    
def init_pyt():
    arrange_cfg()
    create_params_dirs()
    arrange_loggers()
    init_model()
    init_optimizer()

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

# randomize batch order
# weiz 2020-07-02 this funciton is never called
def rand_batches(uttL_in):
    uttL_out = []
    uttN = len(uttL_in)
    start_idxL = list(range(0,uttN,cfg.batchN))
    random.shuffle(start_idxL)
    for start_idx in start_idxL: 
        end_idx = min(start_idx+cfg.batchN, uttN)
        uttL_out += uttL_in[start_idx:end_idx]
   
    return uttL_out 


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

def loss(source):
    rnn.eval()
    loss = 0.0
    count = 0.0
    for fea, lab, fea_sizes, lab_sizes in source:
        fea = Variable(fea.cuda())
        lab = Variable(torch.IntTensor(lab).cuda())
        lab_sizes = Variable(lab_sizes.cuda())
        fea_sizes = Variable(fea_sizes.cuda())

        lab_reshaped = reshape_lab(lab, lab_sizes).cuda()
        this_loss = rnn(fea, lab_reshaped, fea_sizes, lab_sizes)
        loss += torch.sum(this_loss)
        count +=  torch.sum(fea_sizes.data)
        del fea, lab, lab_sizes, fea_sizes, lab_reshaped
    return loss.data.item()/count.data.item()

g_adpsgd_finished_flag = False
def epoch(optimizer,source):
    print("weiz about to start epoch traiing")
    rnn.train()
    totLoss = 0.0
    count = 0.0
    batch = 0
    weiz_loader_idx=0
    global g_adpsgd_finished_flag
    for fea, lab, fea_sizes, lab_sizes in source:
        weiz_loader_idx = weiz_loader_idx+1
        try:
            fea = Variable(fea.cuda())
            lab = Variable(torch.IntTensor(lab).cuda())
            lab_sizes = Variable(lab_sizes.cuda())
            fea_sizes = Variable(fea_sizes.cuda())
            
            lab_reshaped = reshape_lab(lab, lab_sizes).cuda()
            batchsize = fea.data.size()[0] # weiz 2020-07-06, move it up here Q: feature size and lab size dont match ?
            maxlen = fea.data.size()[1] # by collate function we know maxlen is already inplace expanded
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
                pass # weiz 2020-07-28, when using pyblc, i might not to get a max datalength here since i only communicate w/ wieghts
                #print("DDDL mode dataloader line 284 TODO")
                #sys.exit(1)
            n_sub = min(batchsize, int(comm[0].item()*comm[1].item()/cfg.max_prod)+1) # weiz 2020-08-25 ,  helped by Zoltan

            lab_reshaped = reshape_lab(lab, lab_sizes).cuda()
            optimizer.zero_grad()
            #print("weiz n_sub ", n_sub)
            for k in range(n_sub):
                beg = int(k*batchsize/n_sub)
                end = int((k+1)*batchsize/n_sub)
                this_loss = rnn(fea[beg:end], lab_reshaped[beg:end], fea_sizes[beg:end], lab_sizes[beg:end])
                loss = torch.sum(this_loss)
                loss.backward()
                total_norm = nn.utils.clip_grad_norm(rnn.parameters(), cfg.clip)
                totLoss += loss.data.item()
                #print("weiz loss ", loss.data.item())
            # weiz 2020-07-06 pull weights before weights update
            dddl.pull_weights(rnn)
            # end of weiz 2020-07-06 pull weights before weights update
            optimizer.step()
            print("optimizer.step() done")
            # weiz 2020-07-06 push weights after weights update
            dddl.push_weights(rnn)
            torch.cuda.empty_cache() # weiz 2020-10-15 reduce memory footprint
            # weiz end 2020-07-06 push weights after weights update
            count += torch.sum(fea_sizes.data).data.item() # to be comparable with subsampling loss
            logger.debug('batch %d, batchsize %d, n_sub %d, maxlen %d, loss %.2f' % (batch,batchsize,n_sub,maxlen,totLoss/count))
            batch += 1
            if(dddl.ADPSGD == args.sync_mode): # weiz 2020-08-27 handle adpsgd loop termination
                if(dddl.adpsgd_get_epoch() > 1):
                    g_adpsgd_finished_flag=True
                    print("r"+str(dddl.rank)+" exiting in pyt")
                    break
        except:
            print('CUDA Error, skipping batch', maxlen, max_lablen, n_sub)
            traceback.print_exc(file=sys.stdout)
            raise
    return totLoss/count


def train_one_epoch():
    global g_adpsgd_finished_flag
    # train model
    logger.debug('Starting epoch %d' % (args.itr))

   
    # weiz 2020-07-20     
    partL = list(range(args.partN))
    random.shuffle(partL)
    for partX in partL:
        #if partX in [19]: # skip problematic parts
        #    continue
        # training data
        logger.debug('Setting up training data access for '+str(partX))
        # ONLY FOR DEBUGGING !!!
        # weiz 2020-07-06 data loader
        # don't cache data in /tmp for speed -- class cleans up on exit
        trainData = os.path.join(args.data_path,cfg.trainData)
        heldData = os.path.join(args.data_path,cfg.heldData)
        if(dddl.DDP == args.sync_mode):
            cache = tmpcache.TmpCache()
            ctrainData = cache.cache(trainData+'.'+str(partX))
            trnD = SpeechHDF5Dataset(ctrainData)
            trnS = torch.utils.data.distributed.DistributedSampler(trnD,args.world_size,args.rank,shuffle=False)
            trnLoader = DataLoader(trnD,batch_size=cfg.batchN,shuffle=False,num_workers=4,pin_memory=False,collate_fn=collate,sampler=trnS)
        elif(dddl.SINGLE == args.sync_mode):
            trnS = None
            trnLoader = DataLoader(trnD,batch_size=cfg.batchN,shuffle=False,num_workers=4,pin_memory=False,collate_fn=collate,sampler=trnS)
        else:
            print("get dataloader for pyblc")
            trnLoader = get_dddl_data_loader(trainData+'.'+str(partX), dddl.rank, dddl.Nranks)
        #sys.exit(-1)
    
        trnLoss = epoch(optimizer,trnLoader)
        if(g_adpsgd_finished_flag == True):
            break;
        logger.info('epoch= %d part= %d train= %f' % (args.itr, partX, trnLoss))
        if(dddl.DDP == args.sync_mode):
            cache.cleanup()
    if dddl.rank == 0:
        # save parameters
        logger.info('rank %d Saving %s'%(dddl.rank, os.path.join(cfg.paramDir,'%d.rnn'%(args.itr+1))))
        torch.save(rnn.state_dict(), os.path.join(cfg.paramDir,'%d.rnn'%(args.itr+1)))
        logger.info('rank %d Saving %s'%(dddl.rank, os.path.join(cfg.paramDir,'%d.opt'%(args.itr+1))))
        torch.save(optimizer.state_dict(), os.path.join(cfg.paramDir,'%d.opt'%(args.itr+1)))
        #os.remove('init0')
    else:
        pass
        #time.sleep(5) # weiz 2020-07-28 don't know why it crashes towards the very end yet    
    # weiz 2020-07-06
    if(dddl.DDP == args.sync_mode):
        dist.destroy_process_group()
    
    

def main():
    global g_adpsgd_finished_flag  
    # step 1 parse
    parse()
    
    # step 2 init dddl
    rank_seed_mapping = lambda x:args.itr # weiz added on 2020-07-30, so that all learners use the same seed
    dddl.init(args.sync_mode, rank_seed_mapping)
    
    # step 3 init models and datasets
    init_pyt()
    dddl.flatten_and_bcast(rnn)
    start_t = time.perf_counter()
    # step 4 train
    if(dddl.ADPSGD == args.sync_mode):
        dddl.adpsgd_setup(921600/100*args.partN, args.batch, 1) # weiz 2020-08-29, so that we can test speedup and use smaller partN
        while(g_adpsgd_finished_flag == False):
            train_one_epoch()
    else:
        train_one_epoch()
    end_t = time.perf_counter()
    if(dddl.rank==0):
        print("total time(sec): ", end_t-start_t)
    # step 5 finalize
    dddl.finalize()

if __name__ == '__main__':
    main()

