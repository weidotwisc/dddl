"""A modified image folder class

We modify the official PyTorch image folder (https://github.com/pytorch/vision/blob/master/torchvision/datasets/folder.py)
so that this class can load images from both current directory and its subdirectories.
"""

import torch.utils.data as data
import torch

import os
import os.path

import numpy as np
import struct
import math

from PIL import Image





class Loader(data.Dataset):
    
    def make_dataset(self, dir, max_dataset_size=float("inf")):
        images = []
        assert os.path.isdir(dir), '%s is not a valid directory' % dir

        for root, _, fnames in sorted(os.walk(dir)):
            for fname in fnames:
                path = os.path.join(root, fname)
                images.append(path)
        images.sort()
        return images[:min(max_dataset_size, len(images))]


    def dg_loader(self, path):
        
        img = Image.open(path)
                
        data = np.array(img.getdata())
        dim = int(math.sqrt(data.shape[0]))
        data = data.reshape(dim,dim,3)
        if 'A' in path:
            tt = data[:,:,0].reshape(dim,dim,1) 
            data = np.append(data, tt, axis= 2)

#         data = data.transpose(2,0,1)
        
#         data = data / 255.
#         data -= 0.5
#         data /= 0.5
        return img #data #torch.from_numpy(data).float()

    
    def __init__(self, root, nc, transform=None, return_paths=False,
                 loader=dg_loader):
        imgs = self.make_dataset(root)
        if len(imgs) == 0:
            raise(RuntimeError("Found 0 images in: " + root + "\n"
                               "Supported image extensions are: " +
                               ",".join(IMG_EXTENSIONS)))

        self.root = root
        self.nc = nc
        self.length = len(imgs)
        self.imgs = imgs
        self.transform = transform
        self.return_paths = return_paths
        self.loader = loader

    def __getitem__(self, index):
        path = self.imgs[index]
        img = self.dg_loader(path)
        if self.transform is not None:
            img = self.transform(img)
        if self.return_paths:
            return img, path
        else:
            return img

    def __len__(self):
        return len(self.imgs)
    
    def get_path(self, index):
        return self.imgs[index]
