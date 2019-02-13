import math
import sys
import torch
import torch.nn as nn
from torch.autograd import Variable

class RNNModel(nn.Module):
    def __init__(self,type_,inN,hidN,rnnN,projN,outN,clip=0.0,
                 dropout=0.0,initscale=1.0):
        super(RNNModel, self).__init__()
        if type_ in ['LSTM', 'GRU']:
            self.rnn = getattr(nn,type_)(inN, hidN, rnnN, batch_first=True,
                                         dropout=dropout,bidirectional=True)
        else:
            raise ValueError, 'model.RNNModel: Invalid type_= '+str(type_)
        self.proj = nn.Linear(2*hidN, projN, bias=False)
        self.out  = nn.Linear(projN, outN, bias=True)
        self.hidN = hidN
        self.projN = projN
        self.outN = outN
        self.clip = clip
        self.clipN = 0
        self.init_weights(initscale)
        return

    def init_weights(self,initscale):
        projLim = initscale / math.sqrt(2.0*self.hidN)
        self.proj.weight.data.uniform_(-projLim,projLim)
        outLim = initscale / math.sqrt(self.projN)
        self.out.weight.data.uniform_(-outLim,outLim)
        self.out.bias.data.fill_(0)
        return

    def forward(self, in_):
        out, hidden = self.rnn(in_)
        out = out.contiguous()
        out = out.view(-1,2*self.hidN)
        out = self.proj(out)
        out  = self.out(out)
        return out

    def loss(self,criterion,source):
        self.eval()
        loss = 0.0
        count = 0.0
        for fea, lab in source:
            fea = Variable(fea.cuda(),volatile=True)
            lab = Variable(lab.long().view(-1).cuda())
            out = self(fea)
            loss += criterion(out,lab).data[0] * fea.data.size()[0]
            count += fea.data.size()[0]
        return loss/count

    def epoch(self,optimizer,criterion,source):
        self.train()
        totLoss = 0.0
        count = 0.0
        for fea, lab in source:
            fea = Variable(fea.cuda())
            lab = Variable(lab.long().view(-1).cuda())
            optimizer.zero_grad()
            out = self(fea)
            loss = criterion(out,lab)
            loss.backward()
            total_norm = nn.utils.clip_grad_norm(self.parameters(), self.clip)
            if self.clip / (total_norm + 1e-6) < 1:
                self.clipN += 1
            optimizer.step()
            totLoss += loss.data[0] * fea.data.size()[0]
            count += fea.data.size()[0]
        return totLoss/count
