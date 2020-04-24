import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
import sys
from torch.autograd.variable import Variable
import cfg
def eval_loss(net, criterion, testloader):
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
            if(cfg.rank == 0):
                print('[%d/%d]Loss: %.3f | Acc: %.3f%% (%d/%d)'
                      % (batch_idx+1, len(testloader), test_loss/(batch_idx+1), 100.*correct/total, correct, total))
