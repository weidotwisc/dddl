"""A modified image folder class

We modify the official PyTorch image folder (https://github.com/pytorch/vision/blob/master/torchvision/datasets/folder.py)
so that this class can load images from both current directory and its subdirectories.
"""

import torch.utils.data as data
import torch

import os
import os.path

import numpy as np
import pandas as pd
import struct
import math




class Loader(data.Dataset):
    
    def make_dataset(self, dir, max_dataset_size=float("inf")):
        images = []
        assert os.path.isdir(dir), '%s is not a valid directory' % dir

        for root, _, fnames in sorted(os.walk(dir)):           
            for fname in fnames:              
                if 'csv' in fname:                   
                    file_paths_df = pd.read_csv(os.path.join(root, fname), header=None)                    
                    images.extend(list(file_paths_df.iloc[:,0]))
                else:   
                    path = os.path.join(root, fname)
                    images.append(path)
        images.sort()
        print(images[:5])
        print(images[-5:])
        return images[:min(max_dataset_size, len(images))]

    def pairs_loader_base(self, path):

        with open(path, mode='rb') as file: 
            cell = file.read()   

        num_layers = struct.unpack('>H', cell[9:11])[0]
        dim1, dim2 = struct.unpack('>II', cell[11:19])
        data_types = cell[19:(19+num_layers)].decode("utf-8") 
        
#         print(num_layer, dim1, dim2)
#         print(data_types)
        data_start = 19+num_layers
        
        unpack_string = ''
        for i in range(num_layers):
            unpack_string += dim1*dim2*data_types[i]

        data = np.asarray(struct.unpack('>' + unpack_string, cell[data_start:]))
        data = data.reshape(-1, dim1,dim2)

        # java does not have unsigned short, so the data is packed as signed short, now converting to unsigned short
        if 'b'in data_types or 'B' in data_types:
            for i in range(num_layers):
                if data_types[i] == 'b' or data_types[i] == 'B':
                    data[i,:,:] += 128
        if "osm" in path:
            na_val = [242,239,233]
            for i in range(3):
                data[i,:,:][data[i,:,:]==0] = na_val[i]
        
        return data


    def pairs_loader_np(self, path):
        
        data = self.pairs_loader_base(path)        
        data = (np.transpose(data, (1, 2, 0)) ) 

        return data
        

    def pairs_loader(self, path):
        
        data = self.pairs_loader_base(path)  
        
        mean = 128
        sd = 128
        
#         if 'goes' in path:
#             mean = 160
#             sd = 100
            
#         if 'hrrr' in path:
#             mean = 600
#             sd = 100
            
#         if 'hrrr' or 'goes' in path:
#             data = data[:,:,160:]
                      
        data = data - mean
        data = data / sd

        return torch.from_numpy(data[:self.nc,:,:]).float()#.cuda() # weiz 2020-0204 added .cuda()




    def __init__(self, root, nc, transform=None, return_paths=False,
                 loader=pairs_loader, max_dataset_size=float("inf")):
        
        imgs = self.make_dataset(root, max_dataset_size=max_dataset_size)
        
        if len(imgs) == 0:
            raise(RuntimeError("Found 0 images in: " + root + "\n"))

        self.root = root
        self.nc = nc
        self.length = len(imgs)
        self.imgs = imgs
        self.transform = transform
        self.return_paths = return_paths
        self.loader = loader
        
        
    def __getitem__(self, index):
        path = self.imgs[index]
        img = self.pairs_loader(path)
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
