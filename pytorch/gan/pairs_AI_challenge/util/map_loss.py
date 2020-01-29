#from skimage.color import rgb2lab, deltaE_cie76,xyz2lab
from .color_dis_util import rgb2lab, xyz2lab, deltaE_cie76
import numpy as np
import pandas as pd
import traceback
from matplotlib import pyplot as plt
from matplotlib.patches import Polygon as plt_Polygon
import torch
import os
from PIL import Image
# from rasterio.features import shapes as rasterio_shapes
# from shapely.ops import cascaded_union
# from shapely.geometry import MultiPolygon, Polygon
# from shapely.geometry import shape as Shape
# from shapely import wkt
# from .spacenet_utils import evaluateSpaceNetSolution_df

from multiprocessing import Pool
#weiz 2020-01-29, this is the nogdal version
NUM_PROC=20
IOU_THRESDHOLD = 0.3
DEBUG = False
MIN_POLYGON_AREA = 50 ## by pixel
ASPECT_RATIO_THRESHOLD = 1.5

road_colors = [ [255,255,255], ## raod_white
                [248,249,188], ## road_yellow
                [136, 164, 205], ## road_blue
                [248, 213, 172]  ## road_orange
              ]

road_thresholds = [5,5,16,5]

house_colors = [ [195,177,177] ## house 
               ]

house_thresholds = [10]


#from osgeo import ogr, osr, gdal

def map_fea_loss(gen_map, real_map, real_img, rec_img, feas, detach=False):
    """
    gen_map:  pytorch tensor of the generated map
    real_map:  pytorch tensor of the osm map
    real_img: pytorch tensor of the real imageery
    rec_img:  pytorch tensor of the recreated imagery
    """
#     if detach:
#         gen_map = gen_map[0].detach().cpu().numpy() ## needs to float in range [0,1]
#         real_img = real_img[0].detach().cpu().numpy() 
#         rec_img = rec_img[0].detach().cpu().numpy() 
#     else:
    gen_map_np = gen_map[0].detach().cpu().numpy() ## needs to float in range [0,1]
    real_map_np = real_map[0].detach().cpu().numpy() ## needs to float in range [0,1]
    
    gen_map_np *= 0.5
    gen_map_np += 0.5
    real_map_np *=0.5
    real_map_np += 0.5

#     real_img_np = real_img[0].detach().cpu().numpy() 
#     rec_img_np = rec_img[0].detach().cpu().numpy()     
    
    gen_map_np = np.transpose(gen_map_np, (1,2,0))
    real_map_np = np.transpose(real_map_np, (1,2,0))
#     real_img_np = np.transpose(real_img_np, (1,2,0))
#     rec_img_np = np.transpose(rec_img_np, (1,2,0))
    
#     gen_map_np = gen_map_np[:,:,:3]
#     real_img_np = real_img_np[:,:,:3]
#     rec_img_np = rec_img_np[:,:,:3]
#     print(real_img.shape)
#     print(real_img[:5,:5,0])

#     lab = rgb2lab(gen_map_np)
    gen_lab = rgb2lab(gen_map_np)
    real_lab = rgb2lab(real_map_np)
     
    road_colors = [ [255,255,255], ## raod_white
               [248,249,188], ## road_yellow
               [136, 164, 205], ## road_blue
               [248, 213, 172]  ## road_orange
             ]
    
    road_thresholds = [5,5,16,5]
    
    house_colors = [[195,177,177] ## house 
                   ]
    
    house_thresholds = [16]
    loss = 0
    
    if 'road' in feas:
        loss += compute_fea_loss(gen_lab, real_lab, gen_map_np, real_img, rec_img, road_colors, road_thresholds)
    if 'house' in feas:
        loss += compute_fea_loss(gen_lab, real_lab, gen_map_np, real_img, rec_img, house_colors, house_thresholds)

    return loss
    
def compute_fea_loss(gen_lab, real_lab, gen_map_np, real_img, rec_img, colors, thresholds):
    
    img_mask = np.full(gen_map_np.shape[:2], False, dtype=bool)

    for i in range(len(colors)):
        
        color_3d = np.uint8(np.asarray([[colors[i]]]))

        dE = deltaE_cie76(rgb2lab(color_3d), gen_lab)
        
        img_mask |= dE < thresholds[i]
        
#     fig = plt.figure(figsize=(40, 40))
#     ax = fig.add_subplot(121)
#     ax.imshow(img_mask)
            
    for i in range(len(colors)):

        color_3d = np.uint8(np.asarray([[colors[i]]]))

        dE = deltaE_cie76(rgb2lab(color_3d), real_lab)

        img_mask |= dE < thresholds[i]
    
#     ax = fig.add_subplot(122)
#     ax.imshow(img_mask)
#     plt.savefig("mask.jpeg")

    img_mask = torch.from_numpy(img_mask*1).byte()
        
    loss = abs((real_img[:,:,img_mask] - rec_img[:,:,img_mask]).mean())
  
    return loss

def get_mask(gen_lab, real_lab, gen_map_np, real_map_np, colors, thresholds, plot=False):
    

    img_mask_gen_map = np.full(gen_map_np.shape[:2], False, dtype=bool)
    img_mask_real_map = np.full(real_map_np.shape[:2], False, dtype=bool)
     
    for i in range(len(colors)):

        color_3d = np.uint8(np.asarray([[colors[i]]]))

        dE = deltaE_cie76(rgb2lab(color_3d), gen_lab)

        img_mask_gen_map |= dE < thresholds[i]

#         gen_map_cp = gen_map.copy()
#         gen_map_cp[~img_mask_gen_map] = 0.0
#         fig = plt.figure(figsize=(10, 10))
#         ax = fig.add_subplot(111)
#         ax.imshow(gen_map_cp)

    for i in range(len(colors)):

        color_3d = np.uint8(np.asarray([[colors[i]]]))

        dE = deltaE_cie76(rgb2lab(color_3d), real_lab)

        img_mask_real_map |= dE < thresholds[i]
       
    if DEBUG:    
        out_dir = '/mnt/glusterfs/GVolDist1/PAIRS/results/debug/'
        fig = plt.figure(figsize=(40, 40))
        ax = fig.add_subplot(141)
        ax.imshow(img_mask_gen_map)
        ax = fig.add_subplot(142)
        ax.imshow(img_mask_real_map)
        ax = fig.add_subplot(143)
        ax.imshow(img_mask_gen_map & img_mask_real_map)
        ax = fig.add_subplot(144)
        ax.imshow(img_mask_gen_map | img_mask_real_map)
        
        plt.savefig(os.path.join(out_dir,"iou.jpeg"))
        im = Image.fromarray(img_mask_gen_map)
        im.save(os.path.join(out_dir,"img_mask_gen_map.jpeg"))
        im = Image.fromarray(img_mask_real_map)
        im.save(os.path.join(out_dir,"img_mask_real_map.jpeg"))

        fig = plt.figure(figsize=(40, 40))
        ax = fig.add_subplot(111)
        plt.imshow(gen_map_np) 
        plt.savefig(os.path.join(out_dir,"gen_map_np.jpeg"))
        fig = plt.figure(figsize=(40, 40))
        ax = fig.add_subplot(111)
        plt.imshow(real_map_np) 
        plt.savefig(os.path.join(out_dir,"real_map_np.jpeg"))

    return img_mask_gen_map, img_mask_real_map

def compute_iou(gen_lab, real_lab, gen_map_np, real_map_np, colors, thresholds):
    
    img_mask_gen_map, img_mask_real_map = get_mask(gen_lab, real_lab, gen_map_np, real_map_np, colors, thresholds)
    
    intersection = np.sum(img_mask_gen_map & img_mask_real_map)

    union = np.sum(img_mask_gen_map | img_mask_real_map)

    return intersection/union

def map_iou(gen_maps, real_maps, map_fea):

    num_sample = gen_maps.size()[0]

    gen_map_nps  = [gen_maps[i].detach().cpu().numpy() for i in range(num_sample)] ## needs to be float in range [0,1]
    real_map_nps = [real_maps[i].detach().cpu().numpy() for i in range(num_sample)]
    
    jobs = [(gen_map_nps[i], real_map_nps[i], map_fea) for i in range(num_sample)]

    results = Pool(NUM_PROC).starmap(map_iou_helper, jobs)

    return results
    
def map_iou_helper(gen_map_np, real_map_np, map_fea):    
        
    gen_map_np *= 0.5
    gen_map_np += 0.5
    real_map_np *=0.5
    real_map_np += 0.5

    gen_map_np = np.transpose(gen_map_np, (1,2,0))
    real_map_np = np.transpose(real_map_np, (1,2,0))
    
    gen_lab = rgb2lab(gen_map_np)
    real_lab = rgb2lab(real_map_np)

    road_iou, house_iou = None, None
    
    if 'road' in map_fea:
        road_iou = compute_iou(gen_lab, real_lab, gen_map_np, real_map_np, road_colors, road_thresholds)
    
    if 'house' in map_fea:
        house_iou = compute_iou(gen_lab, real_lab, gen_map_np, real_map_np, house_colors, house_thresholds)
        
    return [house_iou, road_iou]

def map_iou_np(gen_map, real_map):
    
    
    gen_map_np = gen_map / 255.0
    real_map_np = real_map / 255.0
    gen_lab = rgb2lab(gen_map_np)
    real_lab = rgb2lab(real_map_np)

    colors = [ [255,255,255], ## raod_white
               [195,177,177], ## house
               [248,249,188], ## road_yellow
               [136, 164, 205], ## road_blue
               [248, 213, 172]  ## road_orange
             ]
    
    thresholds = [5,16,5,16,5]

    img_mask_gen_map = np.full(gen_map_np.shape[:2], False, dtype=bool)
    img_mask_real_map = np.full(real_map_np.shape[:2], False, dtype=bool)
     
    for i in range(len(colors)):

        color_3d = np.uint8(np.asarray([[colors[i]]]))

        dE = deltaE_cie76(rgb2lab(color_3d), gen_lab)

        img_mask_gen_map |= dE < thresholds[i]


    for i in range(len(colors)):

        color_3d = np.uint8(np.asarray([[colors[i]]]))

        dE = deltaE_cie76(rgb2lab(color_3d), real_lab)

        img_mask_real_map |= dE < thresholds[i]
    
    fig = plt.figure(figsize=(40, 40))
    ax = fig.add_subplot(141)
    ax.imshow(img_mask_gen_map)
    ax = fig.add_subplot(142)
    ax.imshow(img_mask_real_map)
    ax = fig.add_subplot(143)
    ax.imshow(img_mask_gen_map & img_mask_real_map)
    ax = fig.add_subplot(144)
    ax.imshow(img_mask_gen_map | img_mask_real_map)

    
    intersection = np.sum(img_mask_gen_map & img_mask_real_map)

    union = np.sum(img_mask_gen_map | img_mask_real_map)

    return intersection/union

def map_fea_loss_np(gen_map, real_img, rec_img):
    """
    gen_map:  pytorch tensor of the generated map
    real_img: pytorch tensor of the real imageery
    rec_img:  pytorch tensor of the recreated imagery
    """
   
    gen_map = gen_map[:,:,:3] / 255.0
    real_img = real_img[:,:,:3] / 255.0
    rec_img = rec_img[:,:,:3] / 255.0

    lab = rgb2lab(gen_map)

    colors =[ [255,255,255], ## raod_white
          [195,177,177], ## house
          [248,249,188], ## road_yellow
          [136, 164, 205], ## road_blue
          [248, 213, 172]  ## road_orange
        ]
    thresholds = [5,16,5,16,5]

    img_mask = np.full(real_img.shape[:2], False, dtype=bool)
     
    for i in range(len(colors)):
        
        color_3d = np.uint8(np.asarray([[colors[i]]]))

        dE = deltaE_cie76(rgb2lab(color_3d), lab)

        print(np.min(dE), np.max(dE))
        
        img_mask |= dE < thresholds[i]
        
        gen_map_cp = gen_map.copy()
        gen_map_cp[~img_mask] = 0.0
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111)
        ax.imshow(gen_map_cp)
 
    gen_map_cp = gen_map.copy()
    real_img_cp = real_img.copy()
    rec_img_cp = rec_img.copy()
    gen_map_cp[~img_mask] = 0.0
    real_img_cp[~img_mask] = 0.0
    rec_img_cp[~img_mask] = 0.0
    
    fig = plt.figure(figsize=(30, 30))
    ax = fig.add_subplot(131)
    ax.imshow(gen_map_cp)
    ax = fig.add_subplot(132)
    ax.imshow(real_img_cp)
    ax = fig.add_subplot(133)
    ax.imshow(rec_img_cp)
    
#     print(np.sum(img_mask))
#     print(np.sum(real_img), np.sum(rec_img))
    
#     real_img[img_mask,:] = 0.0
#     rec_img[img_mask,:] = 0.0 
#     print(real_img[img_mask])
#     print(rec_img[img_mask])
    
    loss = abs(np.mean(real_img[img_mask] - rec_img[img_mask]))
#     print(loss)
   
    return loss

   
