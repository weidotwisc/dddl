from ibmpairs import paw
import numpy as np
import pandas as pd
import struct
from matplotlib import pyplot as plt

import torch
from PIL import Image
import os

import math

import sys
sys.path.append('../')
from models import create_model
from options.test_options import TestOptions

pairs_pass = os.path.join(os.path.dirname(os.path.abspath(__file__)),'ibmpairspass.txt')

def get_inference(model, lat, lon, naip_year, osm_year, dim):
    
    real_naip, i,j,l,k = get_naip_tile(lat, lon, naip_year, dim)
    real_map  = get_osm_tile(lat, lon, osm_year, dim)
    
    real_naip = real_naip[i:l,j:k,:]
    real_map = real_map[i:l,j:k,:]
    
    gen_map   = get_gen_B(model, real_naip)
    gen_naip  = get_gen_A(model, real_map)
    
    rec_naip  = get_rec_A(model, gen_map)
    rec_map   = get_rec_B(model, gen_naip)
    
    rec_naip

    fig = plt.figure(figsize=(30, 30))

    ax = fig.add_subplot(231)
    ax.imshow(real_naip[:,:,:3])

    ax = fig.add_subplot(234)
    ax.imshow(real_map)


    if gen_map is not None:
        ax = fig.add_subplot(232)
        ax.imshow(gen_map)

    if gen_naip is not None:
        ax = fig.add_subplot(235)
        ax.imshow(gen_naip[:,:,:3])

    if rec_naip is not None:
        ax = fig.add_subplot(233)
        ax.imshow(rec_naip[:,:,3])

    if rec_map is not None:
        ax = fig.add_subplot(236)
        ax.imshow(rec_map)

       
     
    return real_naip, real_map, gen_naip, gen_map, rec_naip, rec_map
    

def get_naip_tile(lat, lon, year, dim):
    
    
    PAIRS_USER              = 'rui.zhang@ibm.com'
    PAIRS_SERVER            = 'pairs.res.ibm.com'
    BASE_URI                = '/'
    PAIRS_PASSWORD          = paw.get_pairs_api_password(PAIRS_SERVER, PAIRS_USER, passFile=pairs_pass)
    PAIRS_CREDENTIALS       = (PAIRS_USER, PAIRS_PASSWORD)
    
    naip_level = 26
    bnds = getbbox(lat, lon, naip_level, dim)
    
    start = "{}-01-01T00:00:00Z".format(year)
    end = "{}-12-31T59:59:59Z".format(year)
    
   
    rasterQueryDef = {
        "layers" : [
            {"id" : 49238}, # red
            {"id" : 49239}, # green
            {"id" : 49240}, # blue
            {"id" : 49241}, # NIR
        ],
        "spatial" : {
            "type" :        "square",
            "coordinates" : bnds, 
        },
        "temporal" : {
            "intervals": [
                {
                    "start": start,
                    "end": end
                }
            ]

        }
    }
    
#     print(rasterQueryDef)    
    rasterQuery = paw.PAIRSQuery(
        rasterQueryDef,
        pairsHost   = 'https://'+PAIRS_SERVER,
        auth        = PAIRS_CREDENTIALS,
        baseURI     = BASE_URI,
    )
    # submit and download modified query
    rasterQuery.submit()
    rasterQuery.poll_till_finished(printStatus=True)
    rasterQuery.download()
    rasterQuery.create_layers()
    
    data={}
    
    for i in range(len(list(rasterQuery.metadata.items()))):
        key, meta = list(rasterQuery.metadata.items())[i]
#         print(key)
        if 'Red' in key:
            data['red'] = rasterQuery.data[key]
        elif 'Green' in key:
            data['green'] = rasterQuery.data[key]
        elif 'Blue' in key:
            data['blue'] = rasterQuery.data[key]
        elif 'NIR' in key:
            data['nir'] = rasterQuery.data[key]
             
    ret = np.dstack((data['red'], data['green'], data['blue'], data['nir']))
                    
    ret = ret + 128
    ret[np.isnan(ret)] = 0
     
    ret = ret.astype(int)
    
    i,j,l,k = clip(ret)
    
    return ret, i,j,l,k


def get_goes_tile(lat, lon, start_time, end_time, dim):
    
    
    PAIRS_USER              = 'rui.zhang@ibm.com'
    PAIRS_SERVER            = 'pairs.res.ibm.com'
    BASE_URI                = '/'
    PAIRS_PASSWORD          = paw.get_pairs_api_password(PAIRS_SERVER, PAIRS_USER, passFile=pairs_pass)
    PAIRS_CREDENTIALS       = (PAIRS_USER, PAIRS_PASSWORD)
    
    level = 16
    bnds = getbbox(lat, lon, level, dim)
    
#     start = "{}-01-01T00:00:00Z".format(year)
#     end = "{}-12-31T59:59:59Z".format(year)
    
   
    rasterQueryDef = {
        "layers" : [
            {"id" : 49522}, # red
#             {"id" : 49521}, # green
            {"id" : 49521}, # blue
            {"id" : 49821}, # NIR
        ],
        "spatial" : {
            "type" :        "square",
            "coordinates" : bnds, 
        },
        "temporal" : {
            "intervals": [
                {
                    "start": start_time,
                    "end": end_time
                }
            ]
        }
    }
    
#     print(rasterQueryDef)    
    rasterQuery = paw.PAIRSQuery(
        rasterQueryDef,
        pairsHost   = 'https://'+PAIRS_SERVER,
        auth        = PAIRS_CREDENTIALS,
        baseURI     = BASE_URI,
    )
    # submit and download modified query
    rasterQuery.submit()
    rasterQuery.poll_till_finished(printStatus=True)
    rasterQuery.download()
    rasterQuery.create_layers()
    
    data={}
    
    for i in range(len(list(rasterQuery.metadata.items()))):
        key, meta = list(rasterQuery.metadata.items())[i]
#         print(key)
        if 'ch02' in key:
            data['red'] = rasterQuery.data[key]
            data['red'] = aggregate 
        elif 'Green' in key:
            data['green'] = rasterQuery.data[key]
        elif 'ch01' in key:
            data['blue'] = rasterQuery.data[key]
        elif 'ch03' in key:
            data['nir'] = rasterQuery.data[key]
    
    data['green'] =  0.45 * data['red'] + 0.10 * data['nir'] + 0.45 * data['blue']        
    ret = np.dstack((data['red'], data['green'], data['blue'], data['nir']))
                    
    ret = ret + 128
    ret[np.isnan(ret)] = 0
     
    ret = ret.astype(int)
    
    i,j,l,k = clip(ret)
    
    return ret, i,j,l,k


def clip(img):
        
    i, j = 0, 0
    
    while np.mean(img[i,j]) == 0:
        i += 1
        j += 1     
        
    if np.mean(img[i-1,j]) > 0 and i>0:
        i -= 1       
    elif np.mean(img[i,j-1]) > 0 and j>0:
        j -= 1
        
    
    l, k = img.shape[0]-1, img.shape[1]-1
    
    while np.mean(img[l,k]) == 0:
        l -= 1
        k -= 1        
    if np.mean(img[l-1,k]) > 0:
        l += 1
    elif np.mean(img[l,k-1]) > 0:
        k += 1
        
    if l-i != k-j:
        diff = l-i -k+j
        if diff > 0:
            l = i + (k-j)
        else:
            k = j + (l-i)
    
    return i,j,l,k


def get_osm_tile(lat, lon, year, dim):
    
    PAIRS_USER              = 'rui.zhang@ibm.com'
    PAIRS_SERVER            = 'pairs.res.ibm.com'
    BASE_URI                = '/'
    PAIRS_PASSWORD          = paw.get_pairs_api_password(PAIRS_SERVER, PAIRS_USER, passFile=pairs_pass)
    PAIRS_CREDENTIALS       = (PAIRS_USER, PAIRS_PASSWORD)
    
    level = 26
    bnds = getbbox(lat, lon, level, dim)
    
    start = "{}-01-01T00:00:00Z".format(year)
    end = "{}-12-31T59:59:59Z".format(year)    
   
    rasterQueryDef = {
        "layers" : [
            {"id" : 49842}, # red
            {"id" : 49841}, # green
            {"id" : 49840}, # blue
        ],
        "spatial" : {
            "type" :        "square",
            "coordinates" : bnds, 
        },
        "temporal" : {
            "intervals": [
                {
                    "start": start,
                    "end": end
                }
            ]

        }
    }
    
    rasterQuery = paw.PAIRSQuery(
        rasterQueryDef,
        pairsHost   = 'https://'+PAIRS_SERVER,
        auth        = PAIRS_CREDENTIALS,
        baseURI     = BASE_URI,
    )
    # submit and download modified query
    rasterQuery.submit()
    rasterQuery.poll_till_finished(printStatus=True)
    rasterQuery.download()
    rasterQuery.create_layers()
    
    data={}
    for i in range(len(list(rasterQuery.metadata.items()))):
        key, meta = list(rasterQuery.metadata.items())[i]
        if 'Red' in key:
            data['red'] = rasterQuery.data[key]
        elif 'Green' in key:
            data['green'] = rasterQuery.data[key]
        elif 'Blue' in key:
            data['blue'] = rasterQuery.data[key]
    
    ret = np.dstack((data['red'], data['green'], data['blue']))
                        
    ret = ret + 128

    na_val = [242,239,233]
    for i in range(3):
        ret[:,:,i][np.isnan(ret[:,:,i])] = na_val[i]

    ret = ret.astype(int)
#     ret = clip(ret)
    
    return ret
    

def getbbox(lat, lon, level, dim):
    
    res = (2**(29-level))/1e6
    dx = round(res * dim / 2.0, 6)
    
    
    
    return [round(lat-dx,6), round(lon-dx,6), round(lat+dx,6), round(lon+dx,6)]
    
    
def get_model(checkpoints, model_name, model_run_name, options, epoch=None):
    


    model = create_model(options) 
    
    model.setup(options)   
    
    return model
    

def transform_data(data):
    
    dim = data.shape[0]
    nc = data.shape[-1]
    
    data = np.transpose(data, (2, 0, 1))
    data = data.reshape(-1,nc,dim,dim)
    data = data / 255.
    data -= 0.5
    data /= 0.5
    data = torch.from_numpy(data).float()   
#     print('real_A size: ', data.size())
#     print('real_A max: ', data.max())
#     print('real_A mean:', data.mean())
#     print('real_A snapshot:', data[0,0, 100:110, 100:110])
    return data
    
    
def get_gen_A(model, real_B):
    
    try:
        data = transform_data(real_B)
        with torch.no_grad():
            gen_A = model.netG_B(data)

        gen_A = gen_A[0].cpu().float().numpy()
        gen_A = (np.transpose(gen_A, (1, 2, 0)) + 1) / 2.0 * 255.0 

        gen_A = gen_A.astype(int)
    
        return gen_A
    except:
        return None


def get_gen_B(model, real_A):

    try:
        data = transform_data(real_A)
        with torch.no_grad():
            gen_B = model.netG_A(data)

        gen_B = gen_B[0].cpu().float().numpy()
        gen_B = (np.transpose(gen_B, (1, 2, 0)) + 1) / 2.0 * 255.0    
        gen_B = gen_B.astype(int)
        return gen_B
    except Exception as e: 
        print(e)
        return None

    
def get_rec_A(model, fake_B):
    
    try:
        data = transform_data(fake_B)
        with torch.no_grad():
            rec_A = model.netG_B(data)

        rec_A = rec_A[0].cpu().float().numpy()
        rec_A = (np.transpose(rec_A, (1, 2, 0)) * 0.5 + 0.5) * 255.0 

        rec_A = rec_A.astype(int)
    
        return rec_A
    
    except Exception as e:
        print(e)
        return None


def get_rec_B(model, fake_A):

    try:
        data = transform_data(fake_A)
        with torch.no_grad():
            rec_B = model.netG_A(data)

        rec_B = rec_B[0].cpu().float().numpy()
        rec_B = (np.transpose(rec_B, (1, 2, 0)) + 1) / 2.0 * 255.0    
        rec_B = rec_B.astype(int)
        return rec_B
    except: 
        return None


def pairs_loader_base(path):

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

    num_b = len(bytearray(struct.pack(data_types[0],1)))*dim1*dim2*num_layers
    if len(cell[data_start:]) != num_b:
        raise ValueError('needs {} bytes to unpack, but got {} in pairs_loader_base, file: {}'.format(num_b,len(cell[data_start:]), path ) )
        
    data = np.asarray(struct.unpack('>' + unpack_string, cell[data_start:]))
    data = data.reshape(-1, dim1,dim2)

    # java does not have unsigned short, so the data is packed as signed short, now converting to unsigned short
    if 'b'in data_types or 'B' in data_types:
        for i in range(num_layers):
            if data_types[i] == 'b' or data_types[i] == 'B':
                data[i,:,:] += 128

    if "osm" in path or "map" in path:
        na_val = [242,239,233]
        for i in range(3):
            data[i,:,:][data[i,:,:]==0] = na_val[i]

    return data


def pairs_loader_np(path):

    data = pairs_loader_base(path)

    data = (np.transpose(data, (1, 2, 0)) ) 

    return data


def pairs_loader(path):

    data = pairs_loader_base(path)
    
    mean = 128
    sd = 128

    if 'goes' in path:
        mean = 160
        sd = 100
        data = data[:,150:,:]
    if 'hrrr' in path:
        mean = 600
        sd = 100
        data = data[:,150:,:]

    data = data - mean
    data = data / sd

    return torch.from_numpy(data).float()


# def pairs_loader(path):

#     with open(path, mode='rb') as file: 
#         cell = file.read()    

#     data = np.asarray(struct.unpack('>' + len(cell) * 'b', cell))
#     ## java does not have unsigned short, so the data is packed as signed short, now converting to unsigned short
#     data += 128
#     dim = 512
    
#     data = data.reshape(-1, dim,dim)
    
#     if "B" in path:
#         na_val = [242,239,233]
#         for i in range(3):
#             data[i,:,:][data[i,:,:]==0] = na_val[i]

    
#     data = (np.transpose(data, (1, 2, 0)) ) 


#     return data

def dg_loader(path):

    img = Image.open(path)
    img = img.resize((512, 512), Image.ANTIALIAS)

    data = np.array(img.getdata())
    dim = int(math.sqrt(data.shape[0]))
    data = data.reshape(dim,dim,3)
    
    if 'A' in path:
        tt = data[:,:,0].reshape(dim,dim,1) 
        data = np.append(data, tt, axis= 2)

#     data = data.transpose(2,0,1)

#     data = data / 255.
#     data -= 0.5
#     data /= 0.5
    return data


def get_lat_lon(x, y, level):
    
    res = (2**(29-level))/1e6
    lat = round(y*res - 90., 6)
    lon = round(x*res - 180., 6)
    
    return lat, lon


