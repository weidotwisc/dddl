"""Bidirectional RNN acoustic model decoding"""

import argparse
import cfg
import logging
import math
import os
import sys
import re

import numpy as np

import torch
import torch.nn as nn
from torch.autograd import Variable
torch.set_num_threads(1)

import model_rnnt_test as model

from attila import *
from hlt.attila import convert
import dbase, frontend, misc, search

# customized readAudio
def readFile(self,utt):
    db   = self.db
    chA  = ['X','A','B']
    root = db.getFile(utt)[:-4] + '_' + chA[db.getChannel(utt)]
    beg  = str(int(0.5 + 100.0*db.getFrom(utt))).zfill(7)
    to   = str(int(0.5 + 100.0*db.getTo(utt))).zfill(7)
    name = self.pcmDir + root + '/' + root + '_' + beg + '_' + to + '.wav'
    self.feat.readSphere(name)
    return
frontend.FeAudio.readFile = readFile

# handle command-line arguments
parser = argparse.ArgumentParser(__doc__)
parser.add_argument('-j','--jid',default=0,type=int,help='job index')
parser.add_argument('-n','--jnr',default=1,type=int,help='number of jobs')
parser.add_argument('--log',default='DEBUG',type=str,help='logging level',
                    choices=['DEBUG','INFO','WARNING','ERROR'])
parser.add_argument('-t','--test',default='Hub5.2000',type=str,
                    choices=['Hub5.2000','Hub5.2000.ch','RT02','RT03_ref',
                             'RT04','Dev04F'])
parser.add_argument('expID',type=str,help='experiment identifier')
parser.add_argument('mlpFile',type=str,help='MLP parameters')
parser.add_argument('charlist',type=str,help='List of characters for the model')
args = parser.parse_args()

# dbase
if args.test == 'Hub5.2000':
    dbFile  = '/speech7/saon1/torch/SWB-2000/input/hub5-2000.ref.db'
    normDir = '/speech7/kaudhkh1/e2e/torch/expt/swb/prepare.logmel40.hub5-2000.novtl/cms/cms.logmel/'
    pcmDir  = '/farm/er213/lidia/sriEVAL2000/waveforms/'
elif args.test == 'Hub5.2000.ch':
    dbFile  = '/speech7/saon1/torch/SWB-2000/input/hub5-2000.ref_ch.db'
    normDir = '/speech7/kaudhkh1/e2e/torch/expt/swb/prepare.logmel40.hub5-2000-ch.novtl/cms/cms.logmel/'
    pcmDir  = '/farm/er213/lidia/sriEVAL2000/waveforms/'
else:
    raise ValueError

# if args.test == 'Hub5.2000':
#     dbFile    = '/speech7/saon1/torch/SWB-2000/input/hub5-2000.ref.db'
# elif args.test == 'Hub5.2000.ch':
#     dbFile    = '/speech7/saon1/torch/SWB-2000/input/hub5-2000.ref_ch.db'
# elif args.test == 'RT02':
#     dbFile    = '/speech7/saon1/torch/SWB-2000/input/rt02.ref.db'
# elif args.test == 'RT03_ref':
#     dbFile    = '/speech7/saon1/torch/SWB-2000/input/rt03.ref.db'
# elif args.test == 'RT04':
#     dbFile    = '/speech7/saon1/torch/SWB-2000/input/rt04.ref.db'
# elif args.test == 'Dev04F':
#     dbFile    = '/speech7/saon1/torch/SWB-2000/input/dev04f.db'
# else:
#     raise ValueError

# output directory
ctmDir = 'ctm/%s/%s/' % (args.test,args.expID)
misc.makeDir(ctmDir)

# configure event logging
fmt = '%(asctime)s - %(levelname)-8s - %(name)-8s - %(message)s'
numeric_level = getattr(logging, args.log.upper(), None)
if not isinstance(numeric_level, int):
    raise ValueError('Invalid log level: %s' % args.log)
logging.basicConfig(format=fmt,level=numeric_level,stream=sys.stdout)
logger = logging.getLogger('test.py')

# initialize the model
logger.debug('Initializing model')
rnn = model.RNNTModel(cfg.type_,cfg.inDim,cfg.rnnDepth_tr,cfg.rnnHid_tr,cfg.bidir_tr,
                           cfg.projDim_in_pr,cfg.rnnDepth_pr,cfg.rnnHid_pr,cfg.bidir_pr,cfg.projDim_joint,
                           cfg.outDim,batch_size=cfg.batchN,clip=cfg.clip,dropout=cfg.dropout,initscale=cfg.initscale)
state_dict = torch.load(args.mlpFile,map_location='cpu')
from collections import OrderedDict
new_state_dict = OrderedDict()
for k, v in state_dict.items():
    name = k[7:] # remove first 'module.' only
    new_state_dict[name] = v
rnn.load_state_dict(new_state_dict)
rnn.eval()

# dbase
db = dbase.DB(dirFn=dbase.getFlatDir)
db.init(dbFile,'utterance',False,args.jid,args.jnr,
        jobid=args.expID+'.'+args.test,chunkSize=1)

# frontend
fe                = frontend.FeCombo(db,8000,'logmel')
fe.pcm.pcmDir     = pcmDir
fe.pcm.readMode   = 'speaker'
fe.norm.normMode  = 1
fe.norm.normDir   = normDir
fe.end            = fe.norm
fe.mel.readFilter('/speech7/gakuto5/18_RNNT/02_SWB300/u001a/mel.8khz.40')

def read_charlist(charListFile):
    idx2symD = {}
    idx2symD[0] = '<BLANK>' # blank
    i = 1
    for line in open(charListFile):
        line = line.strip().split(' ')[0]
        idx2symD[i] = line
        i += 1
    return idx2symD

idx2symD = read_charlist(args.charlist)

# ------------------------------------------
# main loop -- need to bring in logMel + D + DD
# ------------------------------------------

f = open(os.path.join(ctmDir,'%d.ctm'%(args.jid)),'w')
for utt in db:
    try:
        fe.end.eval(utt)
    except:
        continue
    logmelA = np.pad(convert.matrixToNumpy(fe.end.feat),((2,2),(0,0)),'edge')
    delta = logmelA[2:,:] - logmelA[:-2,:]
    ddelta = delta[2:,:] - delta[:-2,:]
    buf = np.concatenate((logmelA[2:-2,:],delta[1:-1,:],ddelta),axis=1)
    buf_shift = np.roll(buf, -1, axis=0)
    frameN = buf.shape[0]
    out = np.concatenate((buf,buf_shift),axis=1)
    even = range(0, frameN, 2)
    feaT = torch.from_numpy(out[even])
    frameN = feaT.size()[0]
    dimN   = feaT.size()[1]
    x = Variable(feaT,volatile=True)
    idxL,totscore = rnn.decode_beam_george_v1_0_7(x, beam_size=16, lamda=0)
    hypL = []
    for i in range(len(idxL)):
        sym = idx2symD[idxL[i]]
        hypL.append((sym,i))
    print('hypL:',hypL)
    uttFrom = db.getFrom(utt)
    uttTo = db.getTo(utt)
    hypUniqL = [(x[0],x[1]/100.+uttFrom) for x in hypL if x[0] != '<BLANK>']

    hypUniqL_new = []
    charstr = ''
    for (sym,frame) in hypUniqL:
        if sym == '<SPACE>' and charstr != '':
            hypUniqL_new.append((charstr,frame))
            charstr = ''
        elif sym != '<SPACE>':
            charstr += sym
    hypUniqL = hypUniqL_new
    
    hypUniqL = [(x[0]+'',x[1]) for x in hypUniqL]
    
    # Equally-spaced times between (uttFrom, uttTo)
    hypUniqL = [x[0] for x in hypUniqL]
    if len(hypUniqL) == 0:
        continue
    numHyp = len(hypUniqL)
    frameFrom = int(uttFrom*100)
    frameTo = int(uttTo*100)
    step = int((frameTo+1-frameFrom)/numHyp)
    timesL = [x/100. for x in range(frameFrom,frameTo+1,step)]
    spk = re.sub('(.sph|.wav)','',db.getFile(utt))
    dur = step/100.
    for i in range(len(hypUniqL)):
        file_basename = os.path.splitext(os.path.basename(db.getFile(utt)))[0]
        if uttTo != -1:
            print(utt, file_basename, timesL[i], dur, hypUniqL[i], file=f)
            print(db.getFile(utt), "1", timesL[i], dur, hypUniqL[i])
        else:
            print(utt, file_basename, 0, -1, hypUniqL[i], file=f)
            print(db.getFile(utt), "1", 0, -1, hypUniqL[i])
    f.flush()
    sys.stdout.flush()
f.close()
