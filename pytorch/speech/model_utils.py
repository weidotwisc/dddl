import argparse
import cfg
import os
import torch
import torch.nn as nn
import math
import model
import pickle
from collections import OrderedDict
import numpy as np
import sys
import h5py
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from speechdata import scramble
from speechdata import SubsetSequentialSampler
from speechdata import SpeechHDF5Dataset
import model
from torch.autograd import Variable
from get_para import get_parameters

#matplotlib.use('agg')
parser = argparse.ArgumentParser(__doc__)
parser.add_argument('--param',default='param_path',type=str,help='param directory')
parser.add_argument('--action', default='plot', type=str, help='plot|diff|heldloss')
parser.add_argument('--diff_model1', default='m1', type=str, help='diffed model 1')
parser.add_argument('--diff_model2', default='m2', type=str, help='diffed model 2')
parser.add_argument('--model', default='model.rnn', type=str, help='calculate heldout loss')
args = parser.parse_args()

def loss(net,criterion,source):
    net.eval()
    loss = 0.0
    count = 0.0
    for fea, lab in source:
        fea = Variable(fea.cuda(),volatile=True)
        lab = Variable(lab.long().view(-1).cuda())
        out = net(fea)
        loss += criterion(out,lab).data[0] * fea.data.size()[0]
        count += fea.data.size()[0]
    return loss/count


def build_layer_mapping(net):
    d = OrderedDict()
    cnt = 0
    for name, param in net.named_parameters():
        if(param.requires_grad):
            cnt += 1
            d[name] = param.data.clone()
    print("num of layers: ", cnt)
    print(d)
    return d

def traverse_layer_mapping(d):
    for name,layer in d.items():
        print(name, "len: ", torch.numel(layer))


def diff(net1, net2):
    print("Diffing...")
    for (lname1, lparam1), (lname2, lparam2) in zip(net1.named_parameters(), net2.named_parameters()):
        assert lname1==lname2, ''+lname1+' is not '+lname2
        assert torch.equal(lparam1, lparam2), ''+lname1+' tensor not equal to '+lname2
    print("Same models")

def cal_heldout_loss(net):
    
    heldData = cfg.heldData
    hldF = h5py.File(heldData,'r')
    hldD = SpeechHDF5Dataset(hldF,cfg.seqN)
    hldS = SubsetSequentialSampler(hldD.nonoverlapping())
    hldLoader = DataLoader(hldD,batch_size=cfg.batchN,sampler=hldS,num_workers=1,pin_memory=True)
    xent = nn.CrossEntropyLoss()
    net.cuda()
    xent.cuda()
    hldLoss = loss(net, xent,hldLoader) # Wei added on 2018-03-08
    return hldLoss

def model_parm_stats(layers, plot_dir, hist_dir, idtag):
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.pyplot.switch_backend('agg')
    colors = ['tab:blue','tab:green','tab:red','tab:orange','tab:purple','tab:cyan','tab:olive','tab:brown']
    #colors = ['b','g','r','gray','magenta','k','brown','maroon','coral','darkgoldenrod','sienna','gold','slategray','pink','teal','slateblue','darkred','goldenrod','darkolivegreen','navy','silver','c','khaki','lime','slateblue','tan']
    num_colors = len(colors)
    print('In model_parm_stats')
    stats_array = []
    histo_array = []
    wt_norm_sq = 0.0
    wt_var = 0.0
    tot_numel = 0
    for lname,parm in layers:
        #if hasattr(layer, 'weight') and layer.weight is not None:
        if True:
            parm = layer.weight
            numel = torch.numel(parm)
            tot_numel += numel
            print(lname)
            print('number of weights = ', numel)
            parm_norm = torch.norm(parm).item()
            parm_mean = torch.mean(parm).item()
            parm_median = torch.median(parm).item()
            parm_max = torch.max(parm).item()
            parm_min = torch.min(parm).item()
            parm_std = torch.std(parm).item()
            wt_norm_sq += parm_norm * parm_norm
            wt_var += parm_std * parm_std * (numel - 1)
            stats_array.append([parm_norm, parm_mean, parm_median, parm_max, parm_min, parm_std])
            # histogram info
            parm_flat = parm.view(parm.numel()).cpu()
            num_bins = 100
            parm_histo = torch.histc(parm_flat, bins=num_bins, min=parm_min, max=parm_max)
            #if not isinstance(layer, nn.BatchNorm2d):
            if True:
                plt.hist(parm_flat.detach().numpy(), bins=num_bins)
                plot_path = os.path.join(hist_dir, idtag + '_'+ lname + '_histo.png')
                plt.savefig(fname=plot_path)
                plt.gcf().clear()
            parm_mode_freq = parm_histo.max().item()
            mode_position = parm_histo.argmax().item()
            parm_mode_value = parm_min + (parm_max-parm_min) * mode_position/num_bins
            histo_array.append([parm_mode_freq, numel, parm_mode_value])
            
    #return
    stats_array = np.array(stats_array)
    print(stats_array)
    num_layers = len(stats_array)
    print('number of weight layers', num_layers)
    x_array = list(range(num_layers))
    fig, ax1 = plt.subplots()
    ax1.set_title('Weight stats for layers' + '\n' + 'total norm = ' + str(round(math.sqrt(wt_norm_sq), 4)) + ' total var = ' + str(round(math.sqrt(wt_var/(tot_numel - 1)), 4)))
    ax1.set_xlabel('layers')
    ax1.set_ylabel('weight stats')
    
    label_array = ['norm', 'mean', 'median', 'max', 'min', 'std']
    for i in range(1, stats_array.shape[1]):
        ax1.scatter(x_array, stats_array[:,i] , color=colors[i%num_colors], marker=".", label=label_array[i])

    leg = ax1.legend(loc='upper left')
    ax1.tick_params(axis='y', labelcolor='black')
    
    ax2 = ax1.twinx()
    ax2.scatter(x_array, stats_array[:,0], color='darkolivegreen', label=label_array[0], marker="+")
    ax2.tick_params(axis='y', labelcolor='darkolivegreen')
    leg = ax2.legend(loc='upper center')
    fig.tight_layout()
    plot_path = os.path.join(plot_dir, idtag + '_weight_stats.png')
    plt.savefig(fname=plot_path)
    plt.gcf().clear()

    # plot histogram info
    histo_array = np.array(histo_array)
    print(histo_array)
    fig, ax1 = plt.subplots()
    ax1.set_title('Histogram info for layers')
    ax1.set_xlabel('layers')
    ax1.set_ylabel('frequency')
    ax1.set_yscale('log')
    ax1.scatter(x_array, histo_array[:,0] , color='tab:red', marker=".")
    ax1.scatter(x_array, histo_array[:,1] , color='tab:red', marker="_")
    ax1.tick_params(axis='y', labelcolor='tab:red')
    
    ax2 = ax1.twinx()
    ax2.scatter(x_array, histo_array[:,2], color='tab:blue', marker="*", label='weight value')
    ax2.tick_params(axis='y', labelcolor='tab:blue')
    leg = ax2.legend(loc='best')
    fig.tight_layout()
    plot_path = os.path.join(plot_dir, idtag + '_weight_histo.png')
    plt.savefig(fname=plot_path)
    plt.gcf().clear()


if(args.action=='plot'):
    rnn  = model.RNNModel(cfg.type_,cfg.inN,cfg.hidN,cfg.layerN,cfg.projN,cfg.outN,clip=cfg.clip,dropout=cfg.dropout)
    rnn.load_state_dict(torch.load(args.param))
    d = build_layer_mapping(rnn)
    #traverse_layer_mapping(d)
    model_parm_stats(d, './plot_dir', './hist_dir', 'idtag')
elif(args.action=='diff'):
    r1 = model.RNNModel(cfg.type_,cfg.inN,cfg.hidN,cfg.layerN,cfg.projN,cfg.outN,clip=cfg.clip,dropout=cfg.dropout)
    r2 = model.RNNModel(cfg.type_,cfg.inN,cfg.hidN,cfg.layerN,cfg.projN,cfg.outN,clip=cfg.clip,dropout=cfg.dropout)
    r1.load_state_dict(torch.load(args.diff_model1))
    r2.load_state_dict(torch.load(args.diff_model2))
    diff(r1, r2)

elif(args.action=='heldloss'):
    r = model.RNNModel(cfg.type_,cfg.inN,cfg.hidN,cfg.layerN,cfg.projN,cfg.outN,clip=cfg.clip,dropout=cfg.dropout)
    r.load_state_dict(torch.load(args.model))
    hLoss = cal_heldout_loss(r)
    print(str(args.model)+ " hld loss:" + str(hLoss))
