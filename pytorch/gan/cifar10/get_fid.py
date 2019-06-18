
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
exp_path = './samples/TF_pool.npz'
FID = inception_utils.get_FID_metrics(exp_path, exp_path)
