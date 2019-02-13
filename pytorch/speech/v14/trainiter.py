"""Bidirectional RNN acoustic model SGD training"""

import argparse
import cfg
import h5py
import logging
import math
import os
import cPickle as pickle
import sys
import tmpcache

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from speechdata import scramble
from speechdata import SubsetSequentialSampler
from speechdata import SpeechHDF5Dataset
import model

# handle command-line arguments
parser = argparse.ArgumentParser(__doc__)
parser.add_argument('--itr',default=0,type=int,help='iteration')
parser.add_argument('--part',default=0,type=int,help='subiteration')
parser.add_argument('--partN',default=1,type=int,help='# subiterations')
parser.add_argument('--batch',default=cfg.batchN,type=int,help='batch size')
parser.add_argument('--lr',default=cfg.lr,type=float,help='initial learning rate')
parser.add_argument('--dropout',default=cfg.dropout,type=float,help='dropout rate')
parser.add_argument('--momentum',default=cfg.momentum,type=float,help='momentum')
parser.add_argument('--log',default='INFO',type=str,help='logging level')
parser.add_argument('--anneal',default=10,type=int,
                    help='Iteration to begin annealing')
parser.add_argument('--factor',default=math.sqrt(0.5),type=float,
                    help='annealing factor')
args = parser.parse_args()

# configuration modifier
cfg.batchN   = args.batch
cfg.dropout  = args.dropout
cfg.momentum = args.momentum
if cfg.momentum == 0.0:
    cfg.nesterov = False
# scale down learning rate based on momentum (aim for same steady-state)
cfg.lr       = args.lr * (1.0 - cfg.momentum)
cfg.paramDir = os.path.join(cfg.paramDir,str(cfg.batchN),str(args.lr),
                            str(cfg.dropout),str(args.momentum),
                            str(args.anneal))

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

# set the seed for reproducibility
if args.itr == 0 and args.part == 0:
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)
else:
    ckpt = args.itr if args.part == 0 else args.itr + 1
    logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.rng'%(ckpt))))
    rng_state = torch.load(os.path.join(cfg.paramDir,'%d.rng'%(ckpt)))
    torch.set_rng_state(rng_state)
    if torch.cuda.is_available():
        logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.curng'%(ckpt))))
        rng_state = torch.load(os.path.join(cfg.paramDir,'%d.curng'%(ckpt)))
        torch.cuda.set_rng_state(rng_state)
    
# cache data in /tmp for speed -- class cleans up on exit
cache = tmpcache.TmpCache()
trainData = cache.cache(cfg.trainData)
heldData = cache.cache(cfg.heldData)

# training data
logger.debug('Setting up training data access')
trnF = h5py.File(trainData,'r')
# assume index file is generated separately
trnD = SpeechHDF5Dataset(trnF,cfg.seqN,cfg.indexFile)
if args.part == 0:
    step = scramble(cfg.seqN)[args.itr]
    indexL = [i for i in range(step,len(trnD),cfg.seqN)]
    randL  = [indexL[j] for j in torch.randperm(len(indexL))]
    inc = float(len(indexL)) / args.partN
    for i in range(args.partN):
        beg = int(i * inc)
        end = len(indexL) if i == args.partN - 1 else int((i+1)*inc)
        partFile = os.path.join(cfg.paramDir,'part.%d'%(i))
        with open(partFile,'wb') as partF:
            pickle.dump(randL[beg:end],partF,pickle.HIGHEST_PROTOCOL)
partFile = os.path.join(cfg.paramDir,'part.%d'%(args.part))
with open(partFile,'rb') as partF:
    partL = pickle.load(partF)
trnS = SubsetSequentialSampler(partL)
trnLoader = DataLoader(trnD,batch_size=cfg.batchN,sampler=trnS,num_workers=1,pin_memory=True)

# held-out data
logger.debug('Setting up held-out data access')
hldF = h5py.File(heldData,'r')
hldD = SpeechHDF5Dataset(hldF,cfg.seqN)
hldS = SubsetSequentialSampler(hldD.nonoverlapping())
hldLoader = DataLoader(hldD,batch_size=cfg.batchN,sampler=hldS,num_workers=1,pin_memory=True)

# initialize the model
logger.debug('Initializing model')
logger.debug('CUDNN OK? %s' % (torch.backends.cudnn.is_acceptable(torch.cuda.FloatTensor(1))))
logger.debug('CUDNN-VERSION= %d' % (torch.backends.cudnn.version()))
rnn  = model.RNNModel(cfg.type_,cfg.inN,cfg.hidN,cfg.layerN,cfg.projN,
                      cfg.outN,clip=cfg.clip,dropout=cfg.dropout)
if args.itr == 0 and args.part == 0:
    torch.save(rnn.state_dict(), os.path.join(cfg.paramDir,'%d.rnn'%(args.itr)))
else:
    ckpt = args.itr if args.part == 0 else args.itr + 1
    logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.rnn'%(ckpt))))
    rnn.load_state_dict(torch.load(os.path.join(cfg.paramDir,'%d.rnn'%(ckpt))))
rnn.cuda()

# initialize the optimizer and loss, with annealing
logger.debug('Initializing optimizer')
optimizer = optim.SGD(rnn.parameters(),cfg.lr,cfg.momentum,
                      cfg.dampening,cfg.weight_decay,cfg.nesterov)
if args.itr != 0 or args.part != 0:
    ckpt = args.itr if args.part == 0 else args.itr + 1
    logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.opt'%(ckpt))))
    optimizer.load_state_dict(torch.load(os.path.join(cfg.paramDir,'%d.opt'%(ckpt))))
if args.itr >= args.anneal and args.part == 0:
    optimizer.param_groups[0]['lr'] *= args.factor
xent = nn.CrossEntropyLoss()
xent.cuda()

# train model
logger.debug('Starting epoch %d part %d' % (args.itr, args.part))
trnLoss = rnn.epoch(optimizer,xent,trnLoader)
logger.debug('Total # clipping events= %d' % (rnn.clipN))

# compute held-out loss
logger.debug('Computing held-out loss')
hldLoss = rnn.loss(xent,hldLoader)
print 'Loss=',hldLoss
logger.info('epoch= %d part= %d train= %f held: %f lr: %f' % 
            (args.itr, args.part, trnLoss, hldLoss,
             optimizer.param_groups[0]['lr']))

# save parameters
logger.info('Saving %s'%(os.path.join(cfg.paramDir,'%d.rnn'%(args.itr+1))))
torch.save(rnn.state_dict(), os.path.join(cfg.paramDir,'%d.rnn'%(args.itr+1)))
logger.info('Saving %s'%(os.path.join(cfg.paramDir,'%d.opt'%(args.itr+1))))
torch.save(optimizer.state_dict(), os.path.join(cfg.paramDir,'%d.opt'%(args.itr+1)))
logger.info('Saving %s'%(os.path.join(cfg.paramDir,'%d.rng'%(args.itr+1))))
torch.save(torch.get_rng_state(),os.path.join(cfg.paramDir,'%d.rng'%(args.itr+1)))
if torch.cuda.is_available():
    logger.info('Saving %s'%(os.path.join(cfg.paramDir,'%d.curng'%(args.itr+1))))
    torch.save(torch.cuda.get_rng_state(),os.path.join(cfg.paramDir,'%d.curng'%(args.itr+1)))

# clean up gracefully
trnF.close()
hldF.close()
