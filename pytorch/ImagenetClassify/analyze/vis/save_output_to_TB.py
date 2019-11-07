from tensorboardX import SummaryWriter
import keyword
import torch
import numpy as np
import os
import shutil

from vis.log_read import *


cwd = os.chdir(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
print('Changing directory')
print(os.getcwd())

p = 'vis/experiment_vis1'
if os.path.isdir(p):
    shutil.rmtree(p)
    os.mkdir(p)
writer = SummaryWriter(p, comment="vis/experiment_vis_1")


exp_ids = [
           {'name': 'resnet50', 'path':'exp-resnet50-20190726-135138'},
           {'name': 'resnet152', 'path':'exp-resnet152-20190727-110721'},
            {'name': 'resnet50-poly', 'path':'exp-resnet50-20190728-114405'},
            {'name': 'resnet50-finetune', 'path':'exp-resnet50-20190729-070933'},
           {'name': 'resnext101_32x8d_wsl', 'path':'exp-resnext101_32x8d_wsl-20190726-133405'}]



for exp in exp_ids:

    result = read_res(os.path.join('log', exp['path']))
    x = 0

    for i in range(len(result)):

        print(exp['name'], i, len(result[i]['epoch']))

        for j in range(len(result[i]['epoch'])):

            acc_num = result[i]['acc'][j]
            loss_num = result[i]['loss'][j]

            writer.add_scalars('Accuracy', {exp['name']: acc_num}, x)
            # writer.add_scalars('Loss', {exp['name']: loss_num}, x)
            x += 1

writer.close()
