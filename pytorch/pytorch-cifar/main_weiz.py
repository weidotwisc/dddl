'''Train CIFAR10 with PyTorch.'''
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

import torchvision
import torchvision.transforms as transforms

import os
import time
import argparse
from models import *

#from utils import progress_bar

import cfg
import dp # weiz 2020-04-20 seperate coding from kdd2020 to dp.py
import dataloader
import model_loader
import evaluation
import ckpt

parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
parser.add_argument('--resume', '-r', action='store_true', help='resume from checkpoint')
parser.add_argument('--start_epoch', default=0, help='from which epoch to restart') # weiz 2020-04-26 only assigned when resume is true
## weiz 2019-12-09 starts to add stuff
parser.add_argument('--syncmode', type=int, help='0:single;1:DataParallelTable;2:SYNC;3:dpsgd_adv;4:adpsgd')
parser.add_argument('--epochs', default=320, type=int,help='epochs')
parser.add_argument('--bs', default=128, type=int, help='batch size per gpu')
## weiz 2019-12-09
# weiz 2020-01-09, add differential privacy
parser.add_argument('--algo', default=0, type=int, help='0:baseline, 1-6, per Jie pdf')
parser.add_argument('--stop_clipping', action='store_true', help='turned on when we dont need to clip gradients, but sitll need C to calculate noise by c*sigma')
parser.add_argument('--clipping', '-c', default=0, type=float, help='clipping parameter, if 0 it means no clipping')
parser.add_argument('--sigma', '-s', default=0, type=float, help='sigma')
parser.add_argument('--stats', action='store_true', help='collect min, max, 2-norm of gradients, for each learner')
parser.add_argument('--model',default='resnet',type=str, help='models:vgg|resnet|preactres')
parser.add_argument('--gmin', default=0, type=float, help='gamma min for algo 2')
parser.add_argument('--gmax', default=0, type=float, help='gamma max for algo 2')
parser.add_argument('--b', default=0, type=float, help='the b parameter for algo 2')
parser.add_argument('--js', action='store_true', help='JS denoise')
parser.add_argument('--th', action='store_true', help='TH denoise')
parser.add_argument('--ckpt_dir_path', default="./ckpts", help="checkpoints dir") # weiz 2020-04-26
parser.add_argument('--noise', default=0, type=float, help='add noise, it is the standard deviation of the normal distribution')
# end of weiz 2020-01-09, add differential privacy
args = parser.parse_args()
print(args)
cfg.init(args.syncmode) # weiz, 2019-12-15, step 1, init cfg

device = 'cuda' if torch.cuda.is_available() else 'cpu'
best_acc = 0  # best test accuracy
start_epoch = 0  # start from epoch 0 or last checkpoint epoch

# Data
print('==> Preparing data..')
trainloader, testloader = dataloader.get_data_loaders(args.bs)
classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
# Model
print('==> Building model..')
net = model_loader.get_a_model(args.model)
net = net.to(device)
if device == 'cuda':
    if(args.syncmode == cfg.DPT): # weiz 2019-12-15, this is unique for different models
        net = torch.nn.DataParallel(net)
    cudnn.benchmark = False



#if args.resume:
    # Load checkpoint.
    #print('==> Resuming from checkpoint..')
    #assert os.path.isdir('checkpoint'), 'Error: no checkpoint directory found!'
    #checkpoint = torch.load('./checkpoint/ckpt.pth')
    #net.load_state_dict(checkpoint['net'])
    #best_acc = checkpoint['acc']
    #start_epoch = checkpoint['epoch']


criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
if args.resume:
    start_epoch = int(args.start_epoch) # weiz 2020-04-26  i don't know why  i need int here
    ckpt.load_a_ckpt(net, optimizer, start_epoch, cfg.rank, args.ckpt_dir_path)
    net.cuda()

cfg.flatten_and_bcast(net) # weiz 2019-12-15, step 2, build up the global maps

# the epoch here is realy epoch*num_learners, we assume 16 learners, so the learning rate decays 160 and 240 epoch
# previously without *cfg.Nranks the number was 10 and 15 respectively
def adjust_learning_rate(optimizer, epoch):
    if(epoch*cfg.Nranks!=160 and epoch*cfg.Nranks!=240): 
        return
    if(epoch*cfg.Nranks  == 160):
        args.lr = args.lr / 10;
    elif(epoch *cfg.Nranks == 240):
        args.lr = args.lr / 10;
    for param_group in optimizer.param_groups:
        param_group['lr'] = args.lr


# Training
def train(epoch):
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
        cfg.pull_weights(net) # weiz 2019-12-15, pull weights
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
                dp.weiz_js_denoise(net, cfg.net_numel, args.sigma, args.lr, 1)
            else:
                dp.weiz_js_denoise(net, cfg.net_numel, args.sigma, args.lr, args.clipping)
        elif(args.th):
            if(args.clipping == 0):
                dp.weiz_th_denoise(net, cfg.net_numel, args.sigma, args.lr, 1)
            else:
                dp.weiz_th_denoise(net, cfg.net_numel, args.sigma, args.lr, args.clipping)
        else:
            pass
        cfg.push_weights(net) # weiz 2019-12-15, push weights
        if(args.noise !=0 ): # weiz 2020-05-20 add noise to see if sync can jump out
            dp.weiz_perturb_weights(net, args.noise)
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        if(cfg.rank==0 and False):
            print('[%d/%d]Loss: %.3f | Acc: %.3f%% (%d/%d)'
                  % (batch_idx+1, len(trainloader), train_loss/(batch_idx+1), 100.*correct/total, correct, total))

def test(epoch):
    global best_acc
    net.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            #progress_bar(batch_idx, len(testloader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)'
            #    % (test_loss/(batch_idx+1), 100.*correct/total, correct, total))
            if(cfg.rank == 0):
                print('[%d/%d]Loss: %.3f | Acc: %.3f%% (%d/%d)'
                      % (batch_idx+1, len(testloader), test_loss/(batch_idx+1), 100.*correct/total, correct, total))

    # Save checkpoint.
    acc = 100.*correct/total
    if(cfg.rank == 0):
        print('epoch%d:test_acc:%.3f' % (epoch, acc))
    #if acc > best_acc:
    #    print('Saving..')
    #    state = {
    #        'net': net.state_dict(),
    #        'acc': acc,
    #        'epoch': epoch,
    #    }
    #    if not os.path.isdir('checkpoint'):
    #        os.mkdir('checkpoint')
    #    torch.save(state, './checkpoint/ckpt.pth')
    #    best_acc = acc

### chkpt the randomly initialized models
epoch=0
#if(cfg.rank == 0):    
#    ckpt.save_a_ckpt(net, optimizer, epoch, cfg.rank,args.ckpt_dir_path)
#    cfg.barrier()
#else:
#    cfg.barrier()
#    ckpt.save_a_ckpt(net, optimizer, epoch, cfg.rank,args.ckpt_dir_path)

if(cfg.rank == 0):    
    ckpt.save_a_ckpt(net, optimizer, epoch, cfg.rank,args.ckpt_dir_path)

for epoch in range(start_epoch, args.epochs):
    t1=time.perf_counter()
    train(epoch)
    t2=time.perf_counter()
    evaluation.eval_loss(net, criterion, testloader, epoch+1)
    t3=time.perf_counter()
    if(cfg.rank==0):
        print("train %3d epochs time: %4.2f sec" % (cfg.Nranks, t2-t1))
        print("test time: %4.2f sec" % (t3-t2))
        
    if(cfg.rank==0 and cfg.Nranks > 1):
        ckpt.save_a_ckpt(net, optimizer, epoch+1, cfg.rank,args.ckpt_dir_path)
        
if(cfg.rank==0 and cfg.Nranks==1):
    ckpt.save_a_ckpt(net, optimizer, epoch+1, cfg.rank,args.ckpt_dir_path)

    
cfg.finalize() # step 5, finalize
