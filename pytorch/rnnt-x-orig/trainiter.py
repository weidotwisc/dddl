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
import torch
import tempfile
import pickle

from collections import OrderedDict
from torch.utils.data import DataLoader
from torch.autograd import Variable
from speechdata import SpeechHDF5Dataset,SubsetSequentialSampler

import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import model_rnnt

# handle command-line arguments
parser = argparse.ArgumentParser(__doc__)
parser.add_argument('--startitr',default=0,type=int,help='iteration')
parser.add_argument('--enditr',default=0,type=int,help='iteration')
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
parser.add_argument('--lr_ratio', type=float, default=1.0, help='scaling factor for learning rate') # weiz 2020-11-17
args = parser.parse_args()

lrpath = [0.00005, 0.0001, 0.00015, 0.0002, 0.00025, 0.0003, 0.00035, 0.0004, 0.00045, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.0005, 0.00035, 0.00025, 0.00018, 0.00013, 0.00009, 0.00006, 0.00004, 0.00003, 0.00002, 0.000015, 0.00001, 0.000007, 0.000005, 0.000003, 0.000002 ]
lrpath_new = [i*args.lr_ratio for i in lrpath]
lrpath = lrpath_new # weiz 2020-11-17 add lr path scaling
# initialize the process group
if(args.world_size > 1):
    cur_path= os.getcwd()
    init_path = cur_path +"/init0"
    dist.init_process_group(backend='nccl',init_method=init_path,world_size=args.world_size,rank=args.rank)

# configuration modifier
cfg.batchN   = args.batch
cfg.dropout  = args.dropout
cfg.emb_dropout  = args.emb_dropout
cfg.wdropout  = args.wdropout
cfg.momentum = args.momentum
if cfg.momentum == 0.0:
    cfg.nesterov = False
# scale down learning rate based on momentum (aim for same steady-state)
cfg.paramDir = args.param_path
cfg.paramDir = os.path.join(cfg.paramDir,str(cfg.lr))

# output directory
try:
    os.makedirs(cfg.paramDir)
except:
    if not os.path.isdir(cfg.paramDir):
        raise

# configure event logging
fmt = '%(asctime)s - %(levelname)-8s - %(name)-8s - %(message)s'
numeric_level = getattr(logging, args.log.upper(), None)
if not isinstance(numeric_level, int):
    raise ValueError('Invalid log level: %s' % args.log)
logging.basicConfig(format=fmt,level=numeric_level,stream=sys.stdout)
logger = logging.getLogger('trainiter.py')

    
# don't cache data in /tmp for speed -- class cleans up on exit
trainData = os.path.join(args.data_path,cfg.trainData)
heldData = os.path.join(args.data_path,cfg.heldData)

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

def splitTrain():
    offset = random.randint(0,cfg.batchN*args.world_size)
    print(offset)
    if args.rank == 0:
        nlen = (len(trnD)-offset) - (len(trnD)-offset) % args.world_size
        indexL = [i for i in range(0,nlen)]
        for i in range(args.world_size):
            partFile = os.path.join(cfg.paramDir,'part.%d'%(i))
            with open(partFile,'wb') as partF:
                subuttL = [ trnD.uttL[i+offset] for i in indexL[i::args.world_size]]
                pickle.dump(subuttL,partF,pickle.HIGHEST_PROTOCOL)
    return

# synchronize and normalize gradients
# weiz 2020-11-17, only when args.world_size > 1 synchronizedGrad is called
def synchronizeGrad(gradN,rnn):
    assert args.world_size > 1
    dist.all_reduce(gradN,op=dist.ReduceOp.SUM) 
    flatvec = []
    for layer in rnn.parameters():
        if layer.grad is None:
            continue
        else:
            param = layer.grad.data.view(-1)
            flatvec.append(param)
    flatparams = torch.cat(flatvec, 0)
    flatparams.cuda() # weiz 2020-11-17, fix it , it used to be .cpu()
    dist.all_reduce(flatparams,op=dist.ReduceOp.SUM)
    offset = 0
    for layer in rnn.parameters():
        if layer.grad is None:
            continue
        else:
            numel = layer.numel()
            layer.grad.data = flatparams[offset:offset+numel].view_as(layer.grad.data)
            offset += numel
            #layer.grad.data.div_(args.batch*args.world_size) # weiz 2020-11-17, now that we stick to "mean", we don't divide batch size
    return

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

def epoch(optimizer,source):
    rnn.train()
    currLoss = torch.cuda.FloatTensor(2)
    currLoss.zero_()
    totLoss = 0.0
    count = 0.0
    batch = 0
    for fea, lab, fea_sizes, lab_sizes in source:
        try:
            fea = Variable(fea.cuda())
            lab = Variable(torch.IntTensor(lab).cuda())
            lab_sizes = Variable(lab_sizes.cuda())
            fea_sizes = Variable(fea_sizes.cuda())
            
            lab_reshaped = reshape_lab(lab, lab_sizes).cuda()
            
            maxlen = fea.data.size()[1]
            max_lablen = lab_reshaped.data.size()[1]
            comm = torch.tensor([maxlen,max_lablen]).cuda()
            #dist.all_reduce(comm, op=dist.ReduceOp.MAX)
            batchsize = fea.data.size()[0]
            n_sub = min(batchsize,int(comm[0].item()*comm[1].item()/cfg.max_prod)+1)

            lab_reshaped = reshape_lab(lab, lab_sizes).cuda()
            optimizer.zero_grad()
            currLoss.zero_()
            for k in range(n_sub):
                beg = int(k*batchsize/n_sub)
                end = int((k+1)*batchsize/n_sub)
                this_loss = rnn(fea[beg:end], lab_reshaped[beg:end], fea_sizes[beg:end], lab_sizes[beg:end])
                loss = torch.sum(this_loss)
                loss = loss / n_sub # weiz 2020-12-14, measure it is now compitable with "mean reduction"
                loss.backward()
                currLoss[0] += loss.data.item()
            currLoss[1] += torch.sum(fea_sizes.data).data.item() # to be comparable with subsampling loss
            if(args.world_size > 1): # weiz 2020-11-17, only when we use multi-learner we use synchronizeGrad
                synchronizeGrad(currLoss,rnn)
            total_norm = nn.utils.clip_grad_norm(rnn.parameters(), cfg.clip)
            optimizer.step()
            totLoss += currLoss[0]
            count += currLoss[1]
            logger.debug('batch %d, batchsize %d, n_sub %d, maxlen %d, loss %.5f' % (batch,batchsize,n_sub,maxlen,totLoss/count))
            batch += 1
        except:
            print('CUDA Error, skipping batch', maxlen, max_lablen, n_sub)
    return totLoss/count


# initialize the model
logger.debug('Initializing model')
logger.debug('CUDNN OK? %s' % (torch.backends.cudnn.is_acceptable(torch.cuda.FloatTensor(1))))
logger.debug('CUDNN-VERSION= %d' % (torch.backends.cudnn.version()))
rnn = model_rnnt.RNNTModel(cfg.type_,cfg.inDim,cfg.rnnDepth_tr,cfg.rnnHid_tr,cfg.bidir_tr,
                            cfg.projDim_in_pr,cfg.rnnDepth_pr,cfg.rnnHid_pr,cfg.bidir_pr,cfg.projDim_joint,
                            cfg.outDim,batch_size=cfg.batchN,clip=cfg.clip,dropout=cfg.dropout,
                            emb_dropout=cfg.emb_dropout,wdropout=cfg.wdropout,initscale=cfg.initscale)
if args.init_blstm is not None:
    logger.debug('Loading init_blstm: %s' % args.init_blstm)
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
if args.startitr != 0:
    ckpt = args.startitr
    logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.rnn'%(ckpt))))
    rnn.load_state_dict(torch.load(os.path.join(cfg.paramDir,'%d.rnn'%(ckpt))))


# initialize the optimizer and loss, with annealing
logger.debug('Initializing optimizer')
cfg.lr = lrpath[args.startitr]
optimizer = optim.AdamW(rnn.parameters(),cfg.lr)
if args.startitr != 0:
    ckpt = args.startitr
    logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.opt'%(ckpt))))
    optimizer.load_state_dict(torch.load(os.path.join(cfg.paramDir,'%d.opt'%(ckpt))))


for itr in range(args.startitr, args.enditr):

    # set the seed for reproducibility
    torch.manual_seed(itr)
    random.seed(itr)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(itr)

    # anneal after some epochs
    optimizer.param_groups[0]['lr'] = lrpath[itr]

    # train model
    logger.debug('Starting epoch %d' % (itr))

    partL = list(range(args.partN))
    random.shuffle(partL)
    for partX in partL:
        logger.debug('Setting up training data access for '+str(partX))
        cache = tmpcache.TmpCache()
        ctrainData = cache.cache(trainData+'.'+str(partX))
        trnD = SpeechHDF5Dataset(ctrainData)
        splitTrain()
        if(args.world_size > 1):
            dist.barrier()
        partFile = os.path.join(cfg.paramDir,'part.%d'%(args.rank))
        trnD = SpeechHDF5Dataset(ctrainData,partFile)
        indexL = [i for i in range(len(trnD))]
        trnS = SubsetSequentialSampler(indexL)
        trnN = len(trnS)
        logger.debug('Part %d rank %d |trn|= %d' % (partX,args.rank,trnN))
        trnLoader = DataLoader(trnD,batch_size=cfg.batchN,shuffle=False,num_workers=0,pin_memory=False,collate_fn=collate,sampler=trnS)
        trnLoss = epoch(optimizer,trnLoader)
        logger.info('epoch= %d part= %d train= %f lr= %f' % (itr, partX, trnLoss, optimizer.param_groups[0]['lr']))
        cache.cleanup()

    if args.rank == 0:
        # save parameters
        logger.info('Saving %s'%(os.path.join(cfg.paramDir,'%d.rnn'%(itr+1))))
        torch.save(rnn.state_dict(), os.path.join(cfg.paramDir,'%d.rnn'%(itr+1)))
        logger.info('Saving %s'%(os.path.join(cfg.paramDir,'%d.opt'%(itr+1))))
        torch.save(optimizer.state_dict(), os.path.join(cfg.paramDir,'%d.opt'%(itr+1)))


if(args.world_size > 1):
    print('deinitialize the group')
    dist.destroy_process_group()
