import math
import logging
import sys
import operator
import torch
import torch.nn as nn
from torch.autograd import Variable
from warp_transducer.transducer import RNNTLoss
from weightDrop import WeightDrop

def str2intL(inStr,delim='_'):
    if inStr == '':
        return []
    else:
        return [int(x) for x in inStr.split(delim)]

def intL2str(inIntL,delim='_'):
    return '_'.join(str(x) for x in inIntL)

def logsumexp(a,b):
    return max(a,b) + math.log1p(math.exp(-abs(a-b)))

class RNNTModel(nn.Module):
    '''
    Class for a multi-layer RNN-Transducer model

    inDim           -       input dim for trans network

    Transcription network:
    rnnDepth_tr     -       num of RNN layers for trans network
    rnnHid_tr       -       size of RNN hidden layers for trans network
    bidir_tr        -       flag for bidir trans RNN

    Prediction network:
    projDim_in_pr   -       input proj size for pred network
    rnnDepth_pr     -       num of RNN layers for pred network
    rnnHid_pr       -       size of RNN hidden layers for pred network
    bidir_pr        -       flag for bidir pred RNN

    Joint network:
    projDim_joint   -       proj size for output of both trans/pred networks
    outDim          -       output symbol size

    Other params:
    batch_size  -       batch size
    clip        -       gradient clipping
    dropout     -       prob of dropout
    initscale   -       scale for random init for linear layers
    '''
    def __init__(self,type_,inDim,rnnDepth_tr,rnnHid_tr,bidir_tr,
                projDim_in_pr,rnnDepth_pr,rnnHid_pr,bidir_pr,
                projDim_joint,outDim,
                batch_size,clip=0.0,dropout=0.0,emb_dropout=0.0,wdropout=0.0,initscale=1.0):
        super(RNNTModel, self).__init__()
   
        self.logger = logging.getLogger(__name__)

        if type_ in ['LSTM', 'GRU']:
            self.rnn_tr = WeightDrop(
                getattr(nn,type_)(inDim, rnnHid_tr, rnnDepth_tr, batch_first=True,
                                  dropout=dropout,bidirectional=bidir_tr),
                weights={'weight_hh_l'+str(i) for i in range(rnnDepth_tr)}|
                        {'weight_hh_l'+str(i)+'_reverse' for i in range(rnnDepth_tr)} if bidir_tr else 
                        {'weight_hh_l'+str(i) for i in range(rnnDepth_tr)},
                dropout=wdropout,
                draw_mask_prob=1.0
            )
            self.rnn_pr = WeightDrop(
                getattr(nn,type_)(projDim_in_pr, rnnHid_pr, rnnDepth_pr, batch_first=True,
                                  dropout=dropout,bidirectional=bidir_pr),
                weights={'weight_hh_l'+str(i) for i in range(rnnDepth_pr)}|
                        {'weight_hh_l'+str(i)+'_reverse' for i in range(rnnDepth_pr)} if bidir_pr else 
                        {'weight_hh_l'+str(i) for i in range(rnnDepth_pr)},
                dropout=wdropout,
                draw_mask_prob=1.0
            )
        else:
            raise 'model.RNNModel: Invalid type_= '+str(type_)
        if bidir_tr:
            rnnHid_tr *= 2
        if bidir_pr:
            rnnHid_pr *= 2
        self.proj_in_pr = nn.Embedding(outDim, projDim_in_pr)
        self.proj_tr = nn.Linear(rnnHid_tr, projDim_joint, bias=True)
        self.proj_pr = nn.Linear(rnnHid_pr, projDim_joint, bias=True)
        self.out = nn.Linear(projDim_joint, outDim, bias=True)
        self.dropout = nn.Dropout(dropout)
        self.emb_dropout = nn.Dropout(emb_dropout)

        self.inDim = inDim
        self.rnnDepth_tr = rnnDepth_tr
        self.rnnHid_tr = rnnHid_tr
        self.bidir_tr = bidir_tr
        self.rnnDepth_pr = rnnDepth_pr
        self.rnnHid_pr = rnnHid_pr
        self.bidir_pr = bidir_pr
        self.projDim_joint = projDim_joint
        self.outDim = outDim
        self.clip = clip
        self.clipN = 0
        self.batch_size = batch_size
        self.init_weights(initscale)
        self.criterion = RNNTLoss(blank=0,reduction='sum')
        return

    def init_weights(self,initscale):
        outLim = initscale / math.sqrt(self.rnnHid_tr)
        self.proj_tr.weight.data.uniform_(-outLim,outLim)
        self.proj_tr.bias.data.fill_(0)
        outLim = initscale / math.sqrt(self.rnnHid_pr)
        self.proj_pr.weight.data.uniform_(-outLim,outLim)
        self.proj_pr.bias.data.fill_(0)
        outLim = initscale / math.sqrt(self.projDim_joint)
        self.out.weight.data.uniform_(-outLim,outLim)
        self.out.bias.data.fill_(0)
        return

    def init_by_rnn(self, rnn):
        assert False

    def init_by_blstm(self, rnn_blstm):
        assert False

    def forward_tr(self, x):
        x.cuda()
        '''
        input is batch x seq_len x in_dim
        passes through RNN
        produces batch x seq_len x rnn_pr_hid
        '''
        batch_size, seq_len, _ = x.size()
        x, _ = self.rnn_tr(x)
        x = self.dropout(x)
        return x

    def forward_pr(self, y):
        y.cuda()
        '''
        input is batch x lab_len
        passes through proj layer, gives batch x lab_len x proj_dim
        passes through RNN
        produces batch x lab_len x rnn_tr_hid
        '''
        batch_size, lab_len = y.size()
        y = self.proj_in_pr(y)
        y = self.emb_dropout(y)
        y,_ = self.rnn_pr(y)
        y = self.dropout(y)
        return y

    def forward_joint(self, x, y):
        '''
        inputs are outputs of forward_tr and forward_pr
        x - batch x seq_len x rnn_pr_hid
        y - batch x lab_len x rnn_tr_hid

        1. linear layer
        x -> batch x seq_len x proj_dim
        y -> batch x lab_len x proj_dim

        2. unsqueeze
        x -> batch x seq_len x 1 x proj_dim
        y -> batch x 1 x lab_len x proj_dim

        3. add with automatic broadcasting
        z = x + y -> batch x seq_len x lab_len x proj_dim

        4. non-linearity on z

        5. linear layer
        z -> batch x seq_len x lab_len x out_voc

        6. log-softmax
        '''
        batch_size, seq_len, _ = x.size()
        batch_size, lab_len, _ = y.size()
        x = self.proj_tr(x)
        y = self.proj_pr(y)
        x = torch.unsqueeze(x,2)
        y = torch.unsqueeze(y,1)
        z = nn.Tanh()(x*y) # multiplicative !
        z = z.contiguous()
        z = z.view(batch_size*seq_len*lab_len,self.projDim_joint)
        z = self.out(z)
        z = nn.LogSoftmax(dim=-1)(z)
        z = z.view(batch_size, seq_len, lab_len, self.outDim)
        return z

    def forward(self, fea, lab, fea_sizes, lab_sizes):
        print("weiz in forward")
        tr = self.forward_tr(fea)
        print("weiz fwd 1")
        pr = self.forward_pr(lab)
        print("weiz fwd 2")
        out = self.forward_joint(tr,pr)
        print("weiz fwd 3")
        loss = self.criterion(out, lab[:,1:].int(), fea_sizes, lab_sizes)
        print("weiz fwd 4")
        return loss

    def check_mem(self,max_seq_len):
        assert False


    def decode_greedy(self,fea,max_exp=10):
        '''
        Simple decoder given T x dim acoustic feats in Variable fea
        '''
        self.eval()
        T = fea.size()[0]
        D = fea.size()[1]
        fea = fea.view(1,T,D)

        out_tr = self.forward_tr(fea)
        lab_slice = Variable(torch.zeros(1,1).long().cuda())

        hyp = []
        score = 0
        for t in range(T):
            for i in range(max_exp):
                log_probs = self.forward_joint(out_tr[:,t:t+1,:],self.forward_pr(lab_slice))[-1,-1,-1,:].view(self.outDim)
                val,idx = torch.max(log_probs,0)
                val = val.data[0]
                idx = idx.data[0]
                score += val
                if idx == 0:
                    break
                new_lab = Variable(torch.zeros(1,1).fill_(idx).long().cuda())
                lab_slice = torch.cat((lab_slice,new_lab),dim=1)
                hyp.append(idx)
        
        return hyp, score

    def decode_beam_george(self,fea,beam_size=1):
        '''
        Simple decoder given T x dim acoustic feats in Variable fea
        '''
        self.eval()
        T = fea.size()[0]
        D = fea.size()[1]
        fea = fea.view(1,T,D)

        out_tr = self.forward_tr(fea)

        beam = [((0,), 0)]
        final_hyps = {}
        for i in range(T+T/2): # Max. sequence length estimate = T/2
            new_beam = {}
            for hyp, score in beam:
                u = len(hyp)
                t = i - u + 1
                if t == T:
                    final_hyps[hyp] = score
                    continue
                prev_labels = Variable(torch.IntTensor(hyp).long().cuda().view(1,-1))
                log_probs = self.forward_joint(out_tr[:,t:t+1,:],self.forward_pr(prev_labels))[:,-1,-1,:].view(self.outDim).data

                for v in range(self.outDim):
                    if v == 0: # BLANK
                        new_hyp = hyp
                    else:
                        new_hyp = hyp + (v,)
                    new_score = score + log_probs[v]

                    old_score = new_beam.get(new_hyp, None)
                    if old_score is not None:
                        new_beam[new_hyp] = logsumexp(old_score, new_score)
                    else:
                        new_beam[new_hyp] = new_score

            new_beam = sorted(new_beam.items(), key=lambda x: x[1], reverse=True)
            beam = new_beam[:beam_size]

        final_hyps = sorted(final_hyps.items(), key=lambda x: x[1], reverse=True)
        hyp, score = final_hyps[0]
        return hyp, score

