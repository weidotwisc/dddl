#!/usr/bin/env python3

'''
Executable script for training a Wasserstein GAN on CIFAR-10 data.
'''

import os
import argparse

import torch
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torch import optim
import torchvision.utils
from torch.optim import lr_scheduler
import torchvision.datasets as dset
#from wgan.data import Cifar10Dataset
from wgan.model import Generator, Discriminator
from wgan import lipschitz, progress
import inception_utils
import functools
import big_utils as utils
from tqdm import tqdm, trange

import math
import numpy as np


import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
from torch.nn import Parameter as P
import torchvision


def parse_args():
    '''Parse command-line arguments.'''

    parser = argparse.ArgumentParser(description='WGAN model trainer.')
    parser.add_argument('--epochs', type=int, default=1000, metavar='N',
        help='number of epochs to train (default=1000)')
    parser.add_argument('--gen-iters', type=int, default=100, metavar='N',
        help='generator iterations per epoch (default=100)')
    parser.add_argument('--disc-iters', type=int, default=1, metavar='N',
        help='discriminator iterations per generator iteration (default=5)')
    parser.add_argument('--batch-size', type=int, default=64, metavar='N',
        help='input batch size (default=64)')
    parser.add_argument('--disc-lr', type=float, default=2e-4, metavar='LR',
        help='discriminator learning rate (default=2e-4)')
    parser.add_argument('--gen-lr', type=float, default=2e-4, metavar='LR',
        help='generator learning rate (default=2e-4)')
    parser.add_argument('--unimproved', default=False, action='store_true',
        help='disable gradient penalty and use weight clipping instead')
    parser.add_argument('--dataset', default='cifar10_stats.npz', help='path to stored cifar data')
    parser.add_argument('--n_classes', type=int, default=10, help='number of classes for conditional gan')
    parser.add_argument('--iters', type=int, default=100000, help='number of iters for decay')
    parser.add_argument('--no_fid', action='store_true' , help='turn off fid calc')
    parser.add_argument('--parallel', action='store_true' , help='turn on parralle for fid')

    args = parser.parse_args()

    return args

def main():
    '''Main entrypoint function for training.'''

    # Parse command-line arguments
    parser = utils.prepare_parser()
    parser = utils.add_sample_parser(parser)
    config = vars(parser.parse_args())
    print(config)

    # Create directory for saving outputs
    generator = Generator().cuda()
    discriminator = Discriminator().cuda()
    gen = torch.load(os.path.join('out', 'generator.pth'))['model_state']
    generator.load_state_dict(gen)
    G_batch_size = max(config['G_batch_size'], config['batch_size']) 

    z_, y_ = utils.prepare_z_y(G_batch_size, 128, 10, 'cuda', fp16=False)

    sample = functools.partial(utils.sample, G=generator, z_=z_, y_=y_, config=False)
    x, y = [], []
    print('Sampling %d images and saving them to npz...' % config['sample_num_npz'])
    for i in trange(int(np.ceil(config['sample_num_npz'] / float(G_batch_size)))):
      with torch.no_grad():
        images, labels = sample()
      x += [np.uint8(255 * (images.cpu().numpy() + 1) / 2.)]
      y += [labels.cpu().numpy()]
    x = np.concatenate(x, 0)[:config['sample_num_npz']]
    y = np.concatenate(y, 0)[:config['sample_num_npz']]    
    print('Images shape: %s, Labels shape: %s' % (x.shape, y.shape))
    os.makedirs(config['samples_root'], exist_ok=True)
    npz_filename = '%s/samples.npz' % (config['samples_root'])
    print('Saving npz to %s...' % npz_filename)
    np.savez(npz_filename, **{'x' : x, 'y' : y})

if __name__ == '__main__':
    main()
