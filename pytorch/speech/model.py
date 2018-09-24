import math
import sys
import torch
import torch.nn as nn
import logging
import time
from torch.autograd import Variable
from get_para import get_parameters
class RNNModel(nn.Module):
    def __init__(self,type_,inN,hidN,rnnN,projN,outN,clip=0.0,
                 dropout=0.0,initscale=1.0):
        super(RNNModel, self).__init__()
        if type_ in ['LSTM', 'GRU']:
            self.rnn = getattr(nn,type_)(inN, hidN, rnnN, batch_first=True,
                                         dropout=dropout,bidirectional=True)
            ##self.rnn.flatten_parameters()
            ##self.rnn = nn.DataParallel(self.rnn) # added by Wei 2018-03-05
        else:
            raise ValueError('model.RNNModel: Invalid type_= '+str(type_))
        self.proj = nn.Linear(2*hidN, projN, bias=False)
        self.out  = nn.Linear(projN, outN, bias=True)
        self.hidN = hidN
        self.projN = projN
        self.outN = outN
        self.clip = clip
        self.clipN = 0
        self.init_weights(initscale)
        self.logger = logging.getLogger(__name__) # added by Wei
        self.fwd_cnt = 0 # added by Wei 2018-03-05
        return

    def init_weights(self,initscale):
        projLim = initscale / math.sqrt(2.0*self.hidN)
        self.proj.weight.data.uniform_(-projLim,projLim)
        outLim = initscale / math.sqrt(self.projN)
        self.out.weight.data.uniform_(-outLim,outLim)
        self.out.bias.data.fill_(0)
        return

    def forward(self, in_):
        # added by Wei 2018-03-05
        #self.fwd_cnt = self.fwd_cnt+1
        #if(self.fwd_cnt == -1 ):
            #self.rnn.flatten_parameters()
            #self.rnn = nn.DataParallel(self.rnn)
            #model, grad = get_parameters(self.rnn)
            
        # end of added by Wei 2018-03-05

        out, hidden = self.rnn(in_)
        out = out.contiguous()
        out = out.view(-1,2*self.hidN)
        out = self.proj(out)
        out  = self.out(out)
        return out

    
    
