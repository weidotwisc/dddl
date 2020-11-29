'''Train CIFAR10 with PyTorch.'''
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

import torchvision
import torchvision.transforms as transforms

import os
import sys
import time
import argparse
from models import *

#from utils import progress_bar

import dddl
import pyblc
import dp # weiz 2020-04-20 seperate coding from kdd2020 to dp.py
import dataloader
import model_loader
import evaluation
import ckpt

# global variables
args=None
device=None
trainloader=None
testloader=None
net=None
optimizer=None
criterion=None
# end of global variables

def get_parser():
    parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
    parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
    parser.add_argument('--resume', '-r', action='store_true', help='resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, help='from which epoch to restart') # weiz 2020-04-26 only assigned when resume is true
    ## weiz 2019-12-09 starts to add stuff
    parser.add_argument('--syncmode', type=int, default=0, help='0:single;1:DataParallelTable;2:SYNC;3:dpsgd_adv;4:adpsgd;5:sync_mpi')
    parser.add_argument('--epochs', default=320, type=int,help='epochs')
    parser.add_argument('--bs', default=128, type=int, help='batch size per gpu')
    parser.add_argument('--model',default='resnet',type=str, help='models:vgg|resnet|preactres')
    ## weiz 2019-12-09
    # weiz 2020-01-09, add differential privacy
    parser.add_argument('--algo', default=0, type=int, help='0:baseline, 1-6, per Jie pdf')
    parser.add_argument('--stop_clipping', action='store_true', help='turned on when we dont need to clip gradients, but sitll need C to calculate noise by c*sigma')
    parser.add_argument('--clipping', '-c', default=0, type=float, help='clipping parameter, if 0 it means no clipping')
    parser.add_argument('--sigma', '-s', default=0, type=float, help='sigma')
    parser.add_argument('--stats', action='store_true', help='collect min, max, 2-norm of gradients, for each learner')
    parser.add_argument('--gmin', default=0, type=float, help='gamma min for algo 2')
    parser.add_argument('--gmax', default=0, type=float, help='gamma max for algo 2')   
    parser.add_argument('--b', default=0, type=float, help='the b parameter for algo 2')
    parser.add_argument('--js', action='store_true', help='JS denoise')
    parser.add_argument('--th', action='store_true', help='TH denoise')
    parser.add_argument('--ckpt_dir_path', default="./ckpts", help="checkpoints dir") # weiz 2020-04-26
    parser.add_argument('--noise', default=0, type=float, help='add noise, it is the standard deviation of the normal distribution')
    # end of weiz 2020-01-09, add differential privacy
    parser.add_argument('--solver', default='sgd', type=str, help="sgd|adagrad|adam|adamw") # weiz, 2020-11-08
    return parser
def parse():
    global args
    parser = get_parser()
    args = parser.parse_args(args)
    print(args)


best_acc = 0  # best test accuracy
start_epoch = 0  # start from epoch 0 or last checkpoint epoch

# Data



def init_dataloaders():
    global trainloader
    global testloader
    print('==> Preparing data..')
    trainloader, testloader = dataloader.get_data_loaders(args.bs)
    classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

def init_model_optimizer():
    global net
    global criterion
    global optimizer
    global device 
    # Model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('==> Building model..')
    net = model_loader.get_a_model(args.model)
    net = net.to(device)
    if device == 'cuda':
        if(args.syncmode == dddl.DPT): # weiz 2019-12-15, this is unique for different models
            net = torch.nn.DataParallel(net)
        cudnn.benchmark = True # not sure if we should turn it off for "more correctness" 
    
    # Optimizers
    criterion = nn.CrossEntropyLoss()
    if(args.solver == 'sgd'):
        optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    elif(args.solver == 'adagrad'):
         optimizer = optim.Adagrad(net.parameters(), lr=args.lr)
    elif(args.solver == 'adam'):
        optimizer = optim.Adam(net.parameters(), lr=args.lr)
    elif(args.solver == 'adamw'):
        optimizer = optim.AdamW(net.parameters(),lr=args.lr)
    else:
        print("Unsupported optimizer ", args.solver)
        sys.exit(-1)
    
    if args.resume:
        start_epoch = int(args.start_epoch) # weiz 2020-04-26  i don't know why  i need int here
        ckpt.load_a_ckpt(net, optimizer, start_epoch, dddl.rank, args.ckpt_dir_path)
        net.cuda() # weiz ? then do we need that device line yes as dataloader will need device args to move tensors around

def init_pyt():
        init_dataloaders()
        init_model_optimizer()
    


# the epoch here is realy epoch*num_learners, we assume 16 learners, so the learning rate decays 160 and 240 epoch
# previously without *dddl.Nranks the number was 10 and 15 respectively
def adjust_learning_rate(optimizer, epoch):
    if(epoch*dddl.Nranks!=160 and epoch*dddl.Nranks!=240): 
        return
    if(epoch*dddl.Nranks  == 160):
        args.lr = args.lr / 10;
    elif(epoch *dddl.Nranks == 240):
        args.lr = args.lr / 10;
    for param_group in optimizer.param_groups:
        param_group['lr'] = args.lr


# Training
def train_one_epoch(epoch):
    print('\nEpoch: %d' % epoch)
    adjust_learning_rate(optimizer, epoch)
    net.train()
    train_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        dddl.pull_weights(net) # weiz 2019-12-15, pull weights
        # weiz 2020-01-09
        if(args.algo != 0):
            dp.weiz_perturb_grad(net, args.algo, args)
        if(args.stats):
            dp.weiz_stats_grad(net)
            dp.weiz_stats_weights(net)
        # weiz 2020-01-09
        optimizer.step()
        if(args.js):
            if(args.clipping == 0):
                dp.weiz_js_denoise(net, dddl.net_numel, args.sigma, args.lr, 1)
            else:
                dp.weiz_js_denoise(net, dddl.net_numel, args.sigma, args.lr, args.clipping)
        elif(args.th):
            if(args.clipping == 0):
                dp.weiz_th_denoise(net, dddl.net_numel, args.sigma, args.lr, 1)
            else:
                dp.weiz_th_denoise(net, dddl.net_numel, args.sigma, args.lr, args.clipping)
        else:
            pass
        dddl.push_weights(net) # weiz 2019-12-15, push weights
        if(args.noise !=0 ): # weiz 2020-05-20 add noise to see if sync can jump out
            dp.weiz_perturb_weights(net, args.noise)
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        if(dddl.rank==0 and False):
            print('[%d/%d]Loss: %.3f | Acc: %.3f%% (%d/%d)'
                  % (batch_idx+1, len(trainloader), train_loss/(batch_idx+1), 100.*correct/total, correct, total))



def train():
    epoch=0
    if(dddl.rank == 0):    
        ckpt.save_a_ckpt(net, optimizer, epoch, dddl.rank,args.ckpt_dir_path)
    for epoch in range(start_epoch, args.epochs):
        t1=time.perf_counter()
        train_one_epoch(epoch)
        t2=time.perf_counter()
        evaluation.eval_loss(net, criterion, testloader, epoch+1)
        t3=time.perf_counter()
        if(dddl.rank==0):
            print("train %3d epochs time: %4.2f sec" % (dddl.Nranks, t2-t1))
            print("test time: %4.2f sec" % (t3-t2))
        
        if(dddl.rank==0 and dddl.Nranks > 1 and False): # weiz 2020-11-08, dont checkpoint
            ckpt.save_a_ckpt(net, optimizer, epoch+1, dddl.rank,args.ckpt_dir_path)
        
    if(dddl.rank==0 and dddl.Nranks==1 and False): # weiz 2020-11-08, don't checkpoint
        ckpt.save_a_ckpt(net, optimizer, epoch+1, dddl.rank,args.ckpt_dir_path)

 
 
#  {"p2p_asyncPushWeights", pyblc_p2pAsyncPushWeights, METH_VARARGS, " decentralized asynchronous (atom) push we\
#             ights"},
#    {"p2p_asyncPullWeights", pyblc_p2pAsyncPullWeights, METH_VARARGS, " decentralized asynchronous (atom) pull we\
#                 ights"},
#   {"p2p_asyncGetEpoch", pyblc_p2pAsyncGetEpoch, METH_VARARGS, " decentralized asynchronous (atom) get epoch number"},
#   {"p2p_asyncGetMBs", pyblc_p2pAsyncGetMBs, METH_VARARGS, " decentralized asynchronous (atom) get total minibatches"},
#   {"p2p_asyncSetMinibatchPerEpoch", pyblc_p2pAsyncSetMinibatchPerEpoch, METH_VARARGS, " decentralized asynchronous (atom) set minibatch per epoch"},
#   {"p2p_asyncSetTotalEpochs", pyblc_p2pAsyncSetTotalEpochs, METH_VARARGS, " decentralized asynchronous (atom) set total epochs"},
#    
    
    
def adpsgd_train_setup():
    pyblc.p2p_asyncSetMinibatchPerEpoch(int(50000/args.bs+1))
    pyblc.p2p_asyncSetTotalEpochs(args.epochs)

  
def adpsgd_adjust_learning_rate(optimizer, epoch):
    lr = args.lr
    if(epoch < 160):
        return
    elif (epoch < 240):
        lr = args.lr/10    
    else:
        lr = args.lr/100
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
  
    
def adpsgd_train():
    adpsgd_train_setup() # setup the number of epochs and minibatches per epoch
    finished=0
    train_loss = 0
    correct = 0
    total = 0
    net.train()
    _epoch = 1
    while(finished == 0):
        for batch_idx, (inputs, targets) in enumerate(trainloader):
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            dddl.pull_weights(net) 
            optimizer.step()
            dddl.push_weights(net) #
            _epoch = pyblc.p2p_asyncGetEpoch()
            if(_epoch%16==0 and dddl.rank==0):
                evaluation.eval_loss(net, criterion, testloader, _epoch)
                net.train()
            adpsgd_adjust_learning_rate(optimizer, _epoch)
            if(_epoch > args.epochs):
                print("r" + str(dddl.rank)+" python exiting")
                finished=1
                break
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            if(dddl.rank==0 and False):
                print('[%d/%d]Loss: %.3f | Acc: %.3f%% (%d/%d)'
                      % (batch_idx+1, len(trainloader), train_loss/(batch_idx+1), 100.*correct/total, correct, total))


def main():  
    # step 1 parse
    parse()
    
    # step 2 dddl initializaion
    rank_seed_mapping = lambda x:x # x is rank, so it is a mapping of rank->seed 
    dddl.init(args.syncmode, rank_seed_mapping)
    
    # step 3 init data loaders models, optimizers and bcast the models
    init_pyt()
    dddl.flatten_and_bcast(net)
    
    # step 4 
    if(args.syncmode == dddl.ADPSGD):
        adpsgd_train()
    else:
        train()
    
    # step 5 dddl finalize
    dddl.finalize()

if __name__ == '__main__':
    main()
