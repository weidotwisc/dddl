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
trainsampler=None # weiz 2020-11-28, get a distributed train sampler so that we can reset epoch and etc
testloader=None
net=None
optimizer=None
criterion=None
# end of global variables

def get_parser():
    parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
    parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
    parser.add_argument('--ckpt_dir_path', default="./ckpts", help="checkpoints dir") # weiz 2020-04-26
    parser.add_argument('--resume', '-r', action='store_true', help='resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, help='from which epoch to restart') # weiz 2020-04-26 only assigned when resume is true
    ## weiz 2019-12-09 starts to add stuff
    parser.add_argument('--syncmode', type=str, default='single', help='DDP(-2)|DPT(-1)|single(0)|sync(1)|dpsgd(2)|adpsgd(3)|d1d(4)|sync_mpi(5)|sync_grad(6)') # weiz 2020-11-28, use string as sync mode and let dddl.py assign the integer
    parser.add_argument('--epochs', default=320, type=int,help='epochs')
    parser.add_argument('--bs', default=128, type=int, help='batch size per gpu')
    parser.add_argument('--model',default='resnet',type=str, help='models:vgg|resnet|preactres')
    parser.add_argument('--solver', default='sgd', type=str, help="sgd|adagrad|adam|adamw") # weiz, 2020-11-08
    parser.add_argument('--accumulation_steps', type=int, default=1) # weiz 2020-11-28, accumulate large batch
    parser.add_argument('--eval_epochs', type=int, default=1) # weiz 2022-03-30, added to allow flexible test frequency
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
    global trainsampler
    global testloader
    print('==> Preparing data..')
    trainloader, trainsampler, testloader = dataloader.get_data_loaders(args.bs)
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
        if(args.syncmode == "dpt"): # weiz 2019-12-15, this is unique for different models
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
    adpsgd_adjust_learning_rate(optimizer, epoch) # weiz 2020-11-28, now epoch is epoch in the single learner sense
    net.train()
    train_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        # if(dddl.rank==1):
        #     time.sleep(1)
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        dddl.pull_weights(net) # weiz 2019-12-15, pull weights
        optimizer.step()
        dddl.push_weights(net) # weiz 2019-12-15, push weights
       
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        



def train():
    epoch=0
    for epoch in range(start_epoch, args.epochs):
        if(trainsampler is not None): # weiz 2020-11-20
            trainsampler.set_epoch(epoch)
        t1=time.perf_counter()
        train_one_epoch(epoch)
        if(dddl.rank==0):
            t2=time.perf_counter()
            print("train %3d-th epoch time: %4.2f sec" % (epoch, t2-t1))
            if(((epoch+1)%args.eval_epochs) == 0):
                evaluation.eval_loss(net, criterion, testloader, epoch+1)
                t3=time.perf_counter()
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
    last_eval_epoch = 0
    last_known_epoch = 1
    t1=time.perf_counter() 
    while(finished == 0):
        for batch_idx, (inputs, targets) in enumerate(trainloader):
            # if(dddl.rank==1):
            #     time.sleep(1)
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            dddl.pull_weights(net) 
            optimizer.step()
            dddl.push_weights(net) #
            _epoch = pyblc.p2p_asyncGetEpoch()
            if(_epoch > last_known_epoch and dddl.rank == 0):
                t2=time.perf_counter()
                one_epoch_training_time=(t2-t1)/(_epoch - last_known_epoch)
                print("train %3d-th epoch time: %4.2f sec" % (_epoch, one_epoch_training_time))
                last_known_epoch=_epoch
                t1=time.perf_counter()
            if(_epoch%args.eval_epochs==0 and (_epoch != last_eval_epoch) and dddl.rank==0):
                evaluation.eval_loss(net, criterion, testloader, _epoch)
                net.train()
                last_eval_epoch = _epoch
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
            if(trainsampler is not None): # weiz 2022-03-30, added reshuffle
                trainsampler.set_epoch(_epoch)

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
    if(args.syncmode == "adpsgd"):
        adpsgd_train()
    else:
        train()
    
    # step 5 dddl finalize
    dddl.finalize()

if __name__ == '__main__':
    main()
