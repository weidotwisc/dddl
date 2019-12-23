import datetime
import numpy as np
import os
import random
import sys
import time
import torch
import torch.nn as nn
import torchvision.utils as vutils
import torchvision
import inception_utils
from inception_utils import prepare_inception_metrics
from torch.backends import cudnn
from optimistic_adam import optim as opt_optim

import sys
import glob
import utils
import sys

import utils
import os
from parameters import *
from trainer import Trainer

from parameters import *
from trainer import Trainer_dump
import utils
from sagan_models import Generator, Discriminator
import imageio
from utils import Distribution
from tqdm import trange
def dump(config):
    utils.make_folder('images')
    utils.make_folder('inception')
    utils.make_folder('fid_score')
    config = get_parameters()
    config.command = 'python ' + ' '.join(sys.argv)
    print(config)
    #device = 'cuda'
    device = 'cuda'
    z_ = Distribution(torch.randn(config.batch_size, config.z_dim, requires_grad=False))
    z_.init_distribution('normal', mean=0, var=1)
    z_ = z_.to(device, torch.float32)   
    y_ = Distribution(torch.zeros(config.batch_size, requires_grad=False))
    y_.init_distribution('categorical',num_categories=1000)
    y_ = y_.to(device, torch.int64)
    z_.sample_()
    
    y_.sample_()
    for model_path in glob.glob(config.model_path+'/*.pth'): 
        config.pretrained_model = model_path
        path = 'images/' + model_path.split('/')[-1].split('.')[0]
        print(path)
        trainer = Trainer_dump(config)
        G = Generator(trainer.config.z_dim, trainer.config.g_conv_dim, trainer.num_of_classes).to(trainer.device)
        if config.pretrained_model != '':
            utils.load_pretrained_model(trainer)
        trainer.G = trainer.G.to(device)
        print(path)
        j= 0 
        # Lists to hold images and labels for images
        x, y = [], []
        print('Sampling %d images and saving them to npz...' % trainer.config.num_fid)
        for i in trange(int(np.ceil(config.num_fid / float(config.batch_size)))):
                    
        #for i in trange(int(np.ceil(config['sample_num_npz'] / float(G_batch_size)))):
            with torch.no_grad():
                z_.sample_()
                y_.sample_()
                images = trainer.G(z_,y_)
                x += [np.uint8(255 * (images.cpu().numpy() + 1) / 2.)]
        x = np.concatenate(x, 0)[:trainer.config.num_fid]
        print('Images shape: {0}'.format(x.shape))
        #npz_filename = '%s/%s/samples.npz' % (config['samples_root'], experiment_name)
        npz_filename = path
        print('Saving npz to %s...' % npz_filename)
        np.savez(npz_filename, **{'x' : x})
        #    image = trainer.G(z_,y_)
        #    print(image.size())
        #    image = image.permute(0,3,1,2)
        #    print(image.size())
        #    image /= 255
        #    image = image.detach().cpu().numpy()
        #    print(path+'/'+str(i)+'.jpg')
        #    for x in range(100):
        #       torchvision.utils.save_image(image[x, :, :, :]), '{}.png'.format(j))
        #       j += 1
        #    im = Image.fromarray(image)
        #    im.save(path+'/'+str(i)+'.jpg')
        #    #imageio.imwrite(path+'/'+str(i)+'.jpg', image)
        #    z_.sample_()
        #    y_.sample_()
    if 'cuda' in trainer.device.type and trainer.config.parallel and torch.cuda.device_count() > 1:
        self.G = nn.DataParallel(self.G)
    
if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES']='3'
    config = get_parameters()
    config.command = 'python ' + ' '.join(sys.argv)
    print(config)
    dump(config)
