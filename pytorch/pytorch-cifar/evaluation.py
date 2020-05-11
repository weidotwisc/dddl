import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.variable import Variable
import time
import os
import sys
import argparse
import cfg
import dataloader
import model_loader
import ckpt
def eval_loss(net, criterion, testloader, epoch=0):
    net.cuda()
    net.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to('cuda'), targets.to('cuda')
            outputs = net(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            #progress_bar(batch_idx, len(testloader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)'
            #    % (test_loss/(batch_idx+1), 100.*correct/total, correct, total))
            #if(cfg.rank == 0):
                #print('[%d/%d]Loss: %.3f | Acc: %.3f%% (%d/%d)'
                      #% (batch_idx+1, len(testloader), test_loss/(batch_idx+1), 100.*correct/total, correct, total))
                
    acc = 100.*correct/total
    #if(cfg.rank == 0):
    print('epoch%d:r%d:test_acc:%.3f' % (epoch, cfg.rank, acc))           
###############################################################
#                          MAIN
###############################################################
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='model evaluation')
    parser.add_argument('--model_name', default="resnet", help="model to use")
    parser.add_argument('--ckpt_file_path', default='', help='ckpt file path') # weiz 2020-04-06 add swb300 support
    parser.add_argument('--bs', default=100, type=int, help='batch size for trainloder')
    parser.add_argument('--epoch', default=0, type=int,help='which epoch')
    args = parser.parse_args()
    
    # step 1 load a model
    net = model_loader.load(args.model_name, args.ckpt_file_path)
    
    # step 2 dataloaders
    train_loader, test_loader = dataloader.get_data_loaders(args.bs)
    
    # step 3 eval loss
    criterion = nn.CrossEntropyLoss()
    eval_loss(net, criterion, test_loader, args.epoch)