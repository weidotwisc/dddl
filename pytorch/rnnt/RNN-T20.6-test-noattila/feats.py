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

# ------------------------------------------
# main loop -- need to bring in logMel + D + DD
# ------------------------------------------

for utt in db:
    try:
        fe.end.eval(utt)
    except:
        continue
    np.save('data_ch/'+utt+'.npy', convert.matrixToNumpy(fe.end.feat))
