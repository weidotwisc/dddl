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
from rasterio.features import shapes as rasterio_shapes
from shapely.ops import cascaded_union
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry import shape as Shape
from shapely import wkt
from .spacenet_utils import evaluateSpaceNetSolution_df

from osgeo import ogr, osr, gdal


MIN_POLYGON_AREA = 30 ## by pixel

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
    plot=True    
    if plot:    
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

def map_iou(gen_map, real_map, map_fea):
    
    gen_map_np = gen_map[0].detach().cpu().numpy() ## needs to be float in range [0,1]
    real_map_np = real_map[0].detach().cpu().numpy() 
    
    gen_map_np *= 0.5
    gen_map_np += 0.5
    real_map_np *=0.5
    real_map_np += 0.5

    gen_map_np = np.transpose(gen_map_np, (1,2,0))
    real_map_np = np.transpose(real_map_np, (1,2,0))
    

    gen_lab = rgb2lab(gen_map_np)
    real_lab = rgb2lab(real_map_np)

    road_colors = [ [255,255,255], ## raod_white
                    [248,249,188], ## road_yellow
                    [136, 164, 205], ## road_blue
                    [248, 213, 172]  ## road_orange
                  ]
         
    road_thresholds = [5,5,16,5]
    
    house_colors = [ [195,177,177] ## house 
                   ]
    
    house_thresholds = [16]
    
    road_iou, house_iou = None, None
    
    if 'road' in map_fea:
        road_iou = compute_iou(gen_lab, real_lab, gen_map_np, real_map_np, road_colors, road_thresholds)
    
    if 'house' in map_fea:
        house_iou = compute_iou(gen_lab, real_lab, gen_map_np, real_map_np, house_colors, house_thresholds)
        
    return house_iou, road_iou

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

def mask_to_poly(mask, min_polygon_area_th=MIN_POLYGON_AREA):
    
    '''
    returns list of Dictionaries {'ImageId': image_id, 'BuildingId': building_id, 'poly': poly}
    image_id is a string,
    BuildingId is an integer,
    poly is a ogr.Geometry Polygon
    
    '''
    mask = (mask > 0.5).astype(np.uint8)

## gdal stype transformation, deprecated    
#     c = x-coordinate of the upper-left corner of the upper-left pixel
#     a = width of a pixel
#     b = row rotation (typically zero)
#     f = y-coordinate of the of the upper-left corner of the upper-left pixel
#     d = column rotation (typically zero)
#     e = height of a pixel (typically negative)

## should use this instead, ordering and notation used by the affine Python library
#     a = width of a pixel
#     d = column rotation (typically zero)
#     b = row rotation (typically zero)
#     e = height of a pixel (typically negative)
#     c = x-coordinate of the center of the upper-left pixel
#     f = y-coordinate of the center of the upper-left pixel

#     pixel_size = 0.0008
#     t = [pixel_size, 0.0, 0.0,
#          0.0, -pixel_size, 0.0]
#     myshapes = rshapes(mask.astype(np.int16), mask > 0, transform=t)
    myshapes = rasterio_shapes(mask.astype(np.int16), mask > 0)
#     print(myshapes)
#     for item in myshapes:
#         print(Shape(item[0]))
    poly_list = []
    mp = cascaded_union(
        MultiPolygon([
            Shape(item[0])
            for item in myshapes
        ]))
    
    if isinstance(mp, Polygon):
        df = pd.DataFrame({
            'area_size': [mp.area],
            'poly': [mp],
        })
    else:
        df = pd.DataFrame({
            'area_size': [p.area for p in mp],
            'poly': [p for p in mp],
        })
    
#     min_polygon_area_th *= pixel_size*pixel_size  ## need to convert pixel size to geo-coordinates size

    df = df[df.area_size > min_polygon_area_th].sort_values(
        by='area_size', ascending=False)
#     df.loc[:, 'poly'] = df.poly.apply(lambda x: ogr.CreateGeometryFromWkt(wkt.dumps(
#         x, rounding_precision=0)))

    df.loc[:, 'BuildingId'] = list(range(1, len(df) + 1))
    df.loc[:, 'area_ratio'] = df.area_size / df.area_size.max()
#     print(df)
    return df


def get_f1_metrics(gen_map, real_map, map_fea):
    
    gen_map_np = gen_map[0].detach().cpu().numpy() ## needs to be float in range [0,1]
    real_map_np = real_map[0].detach().cpu().numpy() 
    
    ## un-normalize
    gen_map_np *= 0.5
    gen_map_np += 0.5
    real_map_np *=0.5
    real_map_np += 0.5

    gen_map_np = np.transpose(gen_map_np, (1,2,0))
    real_map_np = np.transpose(real_map_np, (1,2,0))
    
    gen_lab = rgb2lab(gen_map_np)
    real_lab = rgb2lab(real_map_np)

    road_colors = [ [255,255,255], ## raod_white
                    [248,249,188], ## road_yellow
                    [136, 164, 205], ## road_blue
                    [248, 213, 172]  ## road_orange
                  ]
         
    road_thresholds = [5,5,16,5]
    
    house_colors = [ [195,177,177] ## house 
                   ]
    
    house_thresholds = [16]
    
    house_metrics = [0,0,0]
    road_metrics = [0,0,0]
    
    colors = []
    color_thresholds = []
    if 'road' in map_fea:
        colors += road_colors
        color_thresholds += road_thresholds
    if 'house' in map_fea:
        colors += house_colors
        color_thresholds += house_thresholds

    metrics, fig = get_f1_metrics_helper(gen_lab, real_lab, gen_map_np, real_map_np, colors, color_thresholds)
        
    
    return metrics[0], metrics[1], metrics[2], metrics[3], metrics[4], metrics[5], fig
    

def get_f1_metrics_helper(gen_lab, real_lab, gen_map_np, real_map_np, colors, thresholds, plot=True):
     
        
    threshold = 0.5
    
    img_mask_gen_map, img_mask_real_map = get_mask(gen_lab, real_lab, gen_map_np, real_map_np, colors, thresholds, plot=True)
    
    ## turn mask array from bool to int
    gen_poly_df = mask_to_poly(img_mask_gen_map*1)
    real_poly_df = mask_to_poly(img_mask_real_map*1) 
      
#     print("gen_count={}, real_count={}".format( gen_poly_df.shape, real_poly_df.shape))        
    
    tp, fp, fn = 0, 0, 0
    
    gen_poly_df['tag'] = False
    real_poly_df['tag'] = False
    
    if real_poly_df.shape[0] == 0:
        tp, fp, fn = 0, gen_poly_df.shape[0], 0
    else:               
        for i, gen_poly in gen_poly_df.iterrows(): ## iterate through gen_polys
            gp = gen_poly['poly']   
            iou=0
            if not gp.is_valid:
                gp = gp.buffer(0)
            for j, real_poly in real_poly_df.iterrows():
    #             print("proposed polygon {}, real polygon {}".format(i, j))  
                if real_poly['tag']: ## already matched
                    continue
                rp = real_poly['poly']
                if not rp.is_valid:
                    rp = rp.buffer(0)
                try:
                    inter = gp.intersection(rp)
                    if inter.is_empty:
                        continue
                    union = gp.union(rp)
                    iou = inter.area / union.area
    #                 print("proposed polygon {}, real polygon {}, iou={}".format(i, j, iou))  
    #                 plot_current_polys(gp, rp, iou, i, j)       
                    if iou >= threshold:
    #                     print("gen_count={}, real_count={}".format( gen_poly_df.shape[0], real_poly_df.shape[0]))  
                        gen_poly_df.loc[i, 'tag'] = True
                        real_poly_df.loc[j, 'tag'] = True
    #                     print("setting proposed polygon {}, real polygon {} as matched".format(i, j))  
                        break ## found the match for the gen_poly will stop looking further, 
                               ## so that each gen_poly can only be matched with one real poly
                except Exception as e: 
                    print(e)
                    traceback.print_exc()
                    continue
            if iou > threshold:
                tp += 1
            else:
                fp += 1
        fn = real_poly_df.shape[0] - tp

    precision = tp / (tp + fp) if tp+fp != 0 else 1 ## no tp, no fp, should be counted as good, as there is no house, and model predicted no house.
    recall = tp / (tp + fn) if tp+fn != 0 else 1 ## no tp, no fn, should be counted as good, as there is no house, and model predicted missed no house.
    if precision+recall == 0:
        F1 = 0.0 # if both precision and recall are 0, count as F1=0
    else:
        F1 = 2.0 * precision * recall / (precision + recall)
   
    fig = plot_F1_metric_polygons(gen_poly_df, real_poly_df, tp, fp, fn, precision, recall, F1)
    return [tp, fp, fn, precision, recall, F1], fig


def plot_current_polys(gen_poly, real_poly, iou, i, j ):
    
    out_dir = '/mnt/glusterfs/GVolDist1/PAIRS/results/debug/'
    
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111)
    x, y = gen_poly.exterior.xy
    ax.plot(x, y, color='blue', alpha=0.7, linewidth=3, solid_capstyle='round', zorder=2)

    
    x, y = real_poly.exterior.xy
    ax.plot(x, y, color='red', alpha=0.7, linewidth=3, solid_capstyle='round', zorder=2)

    
    ax.set_title('gen {}, real {}: iou={}'.format(i, j, iou))
    
    print("saving: ", os.path.join(out_dir,"poly_{}_{}.jpeg".format(i,j)))
    
    fig.savefig(os.path.join(out_dir,"poly_{}_{}.jpeg".format(i,j)))


def plot_F1_metric_polygons_debug(gen_poly_df, real_poly_df):
    
    out_dir = '/mnt/glusterfs/GVolDist1/PAIRS/results/debug/'
          
    fig = plt.figure(figsize=(60, 20))
    ax = fig.add_subplot(131)
    
    for i, row in gen_poly_df.iterrows():      
        x, y = row['poly'].exterior.xy
        color = 'blue' if row['tag'] else 'cyan'
        ax.plot(x, y, color=color, alpha=0.7, linewidth=3, solid_capstyle='round', zorder=2)
        ax.text(x[0],y[0],i, fontsize=30, color='blue', fontweight='bold')
    
    ax1 = fig.add_subplot(132)
    for i, row in real_poly_df.iterrows():      
        x, y = row['poly'].exterior.xy
        color = 'red' if row['tag'] else 'pink'
        ax1.plot(x, y, color=color, alpha=0.7, linewidth=3, solid_capstyle='round', zorder=2)
        ax1.text(x[-1],y[-1],i, fontsize=30, color='red', fontweight='bold')

    
    tp_gen_polygons = cascaded_union(gen_poly_df['poly'][gen_poly_df['tag']].tolist())
    fp_gen_polygons = cascaded_union(gen_poly_df['poly'][~gen_poly_df['tag']].tolist())
#     for polygon in tp_gen_polygons:        
#         mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='blue', lw=0, alpha=0.8)
#         ax.add_patch(mpl_poly)
#     for polygon in fp_gen_polygons:        
#         mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='cyan', lw=0, alpha=0.5)
#         ax.add_patch(mpl_poly)
    ax.relim()
    ax.autoscale()
        

    tp_real_polygons = cascaded_union(real_poly_df['poly'][real_poly_df['tag']].tolist())
    fp_real_polygons = cascaded_union(real_poly_df['poly'][~real_poly_df['tag']].tolist())
#     print('>>>>>>>>>>>>>>>', len(tp_real_polygons))
#     ax1 = fig.add_subplot(132)
#     for polygon in tp_real_polygons:        
#         mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='red', lw=0, alpha=0.8)
#         ax1.add_patch(mpl_poly)
#     for polygon in fp_real_polygons:        
#         mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='pink', lw=0, alpha=0.5)
#         ax1.add_patch(mpl_poly)
#     ax1.relim()
    ax1.autoscale()
    
    ax2 = fig.add_subplot(133)    
        
    for polygon in tp_gen_polygons:        
        mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='blue', lw=0, alpha=0.8)
        ax2.add_patch(mpl_poly)
    for polygon in fp_gen_polygons:        
        mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='cyan', lw=0, alpha=0.5)
        ax2.add_patch(mpl_poly)
    for polygon in tp_real_polygons:        
        mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='red', lw=0, alpha=0.8)
        ax2.add_patch(mpl_poly)
    for polygon in fp_real_polygons:        
        mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='pink', lw=0, alpha=0.5)
        ax2.add_patch(mpl_poly)
    ax2.relim()
    ax2.autoscale()
        
    fig.savefig(os.path.join(out_dir,"F1.jpeg"))
 
    pass


def plot_F1_metric_polygons(gen_poly_df, real_poly_df, tp, fp, fn, precision, recall, F1):
    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
      
    fig = plt.figure(figsize=(20, 20))
    canvas = FigureCanvas(fig)
    ax = fig.add_subplot(111)
    
    tp_gen_polygons = cascaded_union(gen_poly_df['poly'][gen_poly_df['tag']].tolist())
    fp_gen_polygons = cascaded_union(gen_poly_df['poly'][~gen_poly_df['tag']].tolist())

    tp_real_polygons = cascaded_union(real_poly_df['poly'][real_poly_df['tag']].tolist())
    fp_real_polygons = cascaded_union(real_poly_df['poly'][~real_poly_df['tag']].tolist())
    print(tp_gen_polygons.geom_type)
    if tp_gen_polygons.geom_type == 'MultiPolygon':
        for polygon in tp_gen_polygons:        
            mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='blue', lw=0, alpha=0.8)
            ax.add_patch(mpl_poly)
    elif tp_gen_polygons.geom_type == 'Polygon':
        mpl_poly = plt_Polygon(np.array(tp_gen_polygons.exterior), fc='blue', lw=0, alpha=0.8)
        ax.add_patch(mpl_poly)
    
    if fp_gen_polygons.geom_type == 'MultiPolygon':
        for polygon in fp_gen_polygons:        
            mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='cyan', lw=0, alpha=0.5)
            ax.add_patch(mpl_poly)
    elif fp_gen_polygons.geom_type == 'Polygon':
        mpl_poly = plt_Polygon(np.array(fp_gen_polygons.exterior), fc='cyan', lw=0, alpha=0.5)
        ax.add_patch(mpl_poly)
    print(tp_real_polygons.geom_type)    
    if tp_real_polygons.geom_type == 'MultiPolygon':
        for polygon in tp_real_polygons:        
            mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='red', lw=0, alpha=0.8)
            ax.add_patch(mpl_poly)
    elif tp_real_polygons.geom_type == 'Polygon':
        mpl_poly = plt_Polygon(np.array(tp_real_polygons.exterior), fc='red', lw=0, alpha=0.8)
        ax.add_patch(mpl_poly)
   
    if fp_real_polygons.geom_type == 'MultiPolygon':        
        for polygon in fp_real_polygons:        
            mpl_poly = plt_Polygon(np.array(polygon.exterior), fc='pink', lw=0, alpha=0.5)
            ax.add_patch(mpl_poly)
    elif fp_real_polygons.geom_type == 'Polygon':
            mpl_poly = plt_Polygon(np.array(fp_real_polygons.exterior), fc='pink', lw=0, alpha=0.5)
            ax.add_patch(mpl_poly)
    
    ax.set_title('precision={}, recall={}, F1={}, tp={}, fp={}, fn={}'.format(precision,recall,F1,tp,fp,fn), fontsize=20)
    
    ax.relim()
    ax.autoscale()
    canvas.draw() 
    data = np.fromstring(fig.canvas.tostring_rgb(), dtype=np.uint8, sep='')
    data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    return data
        
    