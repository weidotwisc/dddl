
import os
import sys
import numpy as np
import pandas as pd
import struct
import math
import skimage
import logging
from PIL import Image
import argparse

import random 



sys.path.append('../')
import data.pairs_loader as pairs_loader
# sys.path.append(os.path.join(os.path.dirname(__file__),'../')))

import util.libs as lib#; reload(lib)

from multiprocessing import Pool


"""
This script will take a path as input, then will iterate through the sub dirs (paried or single), write data files meeting  criterions into a file, which can later be used in pairs loader as testing data.

criterions:
  + the difference on entropy between image and map is less than threshold_entro_diff
  + there are houses labeled in the map, or there is no house at all.



```bash
source activate py36

city=Austin
nohup python /home/zhangrui/image_map/scripts/pairs_training_data_list_gen.py \
  --root_dir /pairsdatafs03/ipyparallel-software/data/AI_Challenge/TX/$city \
  --trainA naip \
  --trainB osm \
  > ${city}.logs 2>&1 & 
tail -f ${city}.logs
```

"""

entro_min = {'A': None, 'B': None} ## for OSM use 1.82
entro_max = {'A': None, 'B': None}

tr_val_split = None

seed = 1234


def process_single_dir(dir_A, nameA, output_file_base, check_daylight=False):    
    
    """
    This function will iterate through files in dir_A filtering out files that meet the criterion
        
    """
    
    print(dir_A)
        
    images = [x for x in set(os.listdir(dir_A)) if x.endswith('.pa') ]

    if check_daylight:
        images = check_day_light(images)
    
    print(">>>>> Number of samples in dir: ", len(images))
    
    results = []

    pool = Pool(10)
    for result in pool.starmap(mp_worker, [(x, dir_A, dir_B) for x in images]):
        if result is not None: results.append(result)
    print(results[:10])
    
    if tr_val_split:
        assert tr_val_split <1, "tr_val_split should be a float between 0 to 1, but got {}".format(tr_val_split)
        random.shuffle(results)
        split = int((len(results)+1)*tr_val_split)
        tr = results[:split]
        val = results[split:]

        output_file_tr = os.path.join(dir_A, '_'.join([output_file_base,name_A,'tr']) + '.csv')                             
        with open(output_file_tr, 'w') as f:
            for tt in tr:
                f.write('{}\n'.format(os.path.join(dir_A, tt)))
        print(">>>>>> Number of output train sample: ", len(tr))
        print(">>>>>> Train file writen to: ", output_file_tr) 

        output_file_val = os.path.join(dir_A, '_'.join([output_file_base,name_A,'val']) + '.csv')                             
        with open(output_file_val, 'w') as f:
            for tt in val:
                f.write('{}\n'.format(os.path.join(dir_A, tt)))
        print(">>>>>> Number of output validation sample: ", len(val))
        print(">>>>>> Train file writen to: ", output_file_val) 

      
    else:     
        output_file = os.path.join(dir_A, output_file_base + '.csv' )                                
        with open(output_file, 'w') as f:
            for result in results:
                f.write('{}\n'.format(os.path.join(dir_A, result)))
        print(">>>>>> Number of output sample: ", len(results))
        print(">>>>>> File writen to: ", output_file) 


def process_paired_dir(dir_A, dir_B, name_A, name_B, output_file_base, check_daylight=False):    
    
    """
    This function will iterate through files in both dir filtering out files that meet the criterion
    
    assumptions:
      1. files in dir_A and dir_B should have matching names
      2. 
    
    """
    
    print(dir_A, dir_B)
        
    images = [x for x in set(os.listdir(dir_A)).intersection( set(os.listdir(dir_B))) if x.endswith('.pa') ]

    if check_daylight:
        images = check_day_light(images)
    
    print(">>>>> Number of samples in dir: ", len(images))
    
    results = []
#     mp_worker(images[0], dir_A, dir_B)
    pool = Pool(10)
    for result in pool.starmap(mp_worker, [(x, dir_A, dir_B) for x in images]):
        # (filename, count) tuples from worker
        if result is not None: results.append(result)
    print(results[:10])

    if tr_val_split:
        assert tr_val_split <1, "tr_val_split should be a float between 0 to 1, but got {}".format(tr_val_split)
        random.shuffle(results)
        split = int((len(results)+1)*tr_val_split)
        tr = results[:split]
        val = results[split:]

        output_file_A_tr = os.path.join(dir_A, '_'.join([output_file_base,name_A,'tr']) + '.csv')                             
        output_file_B_tr = os.path.join(dir_B, '_'.join([output_file_base,name_B,'tr']) + '.csv')                             
        with open(output_file_A_tr, 'w') as f:
            for tt in tr:
                f.write('{}\n'.format(os.path.join(dir_A, tt)))
        with open(output_file_B_tr, 'w') as f:
            for tt in tr:
                f.write('{}\n'.format(os.path.join(dir_B, tt)))
        print(">>>>>> Number of output train sample: ", len(tr))
        print(">>>>>> Train file writen to: ", output_file_A_tr) 
        print(">>>>>> Train file writen to: ", output_file_B_tr) 

        output_file_A_val = os.path.join(dir_A, '_'.join([output_file_base,name_A,'val']) + '.csv')                             
        output_file_B_val = os.path.join(dir_B, '_'.join([output_file_base,name_B,'val']) + '.csv')                             
        with open(output_file_A_val, 'w') as f:
            for tt in val:
                f.write('{}\n'.format(os.path.join(dir_A, tt)))
        with open(output_file_B_val, 'w') as f:
            for tt in val:
                f.write('{}\n'.format(os.path.join(dir_B, tt)))
        print(">>>>>> Number of output validation sample: ", len(val))
        print(">>>>>> Train file writen to: ", output_file_A_val) 
        print(">>>>>> Train file writen to: ", output_file_B_val) 

      
    else:     
        output_file_A = os.path.join(dir_A, '_'.join([output_file_base,name_A]) + '.csv')                               
        output_file_B = os.path.join(dir_B, '_'.join([output_file_base,name_B]) + '.csv')                               
        with open(output_file_A, 'w') as f:
            for result in results:
                f.write('{}\n'.format(os.path.join(dir_A, result)))
        with open(output_file_B, 'w') as f:
            for result in results:
                f.write('{}\n'.format(os.path.join(dir_B, result)))
        print(">>>>>> Number of output sample: ", len(results))
        print(">>>>>> File writen to: ", output_file_A) 
        print(">>>>>> File writen to: ", output_file_B) 

        

        
def check_day_light(images):
    
    return [x for x in images if int(x[9:11]) in (list(range(12,23))+[0])]
    
    
def check_entro(filepath, min_entro=None, max_entro=None):
    
    if not os.path.isfile(filepath):
        print("file {} not found".format(filepath))
        return None
    
    assert min_entro or max_entro, "must have at least one entro criterion"

    try:
        dd = lib.pairs_loader_np(filepath)
    except:
        return False
    if dd.shape[2] > 3: 
        dd = dd[:,:,3]

    img = Image.fromarray(dd.astype('uint8'))

    ent = skimage.measure.shannon_entropy(img)

    if min_entro and ent < min_entro:
        return False
    
    if max_entro and ent > max_entro:
        return False
    
    return True
    
    

def mp_worker(filename, dir_A, dir_B=None):
        
    if entro_min['A'] or entro_max['A']:
        filepath = os.path.join(dir_A, filename)
        if not check_entro(filepath, entro_min['A'], entro_max['A']):
            return None
     
    if dir_B:
        if entro_min['B'] or entro_max['B']:
            filepath = os.path.join(dir_B, filename)
            if not check_entro(filepath, entro_min['B'], entro_max['B']):
                return None

    return filename



if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_dir', help='the root dir of the data, should have at least two sub-dirs')
    parser.add_argument('--dirA', help='the sub dir for A')
    parser.add_argument('--dirB', help='the sub dir for B')
    parser.add_argument('--min_entro_A', type=float, help = 'the minimum entropy for A')
    parser.add_argument('--min_entro_B', type=float, help = 'the minimum entropy for B')
    parser.add_argument('--max_entro_A', type=float, help = 'the maximum entropy for A')
    parser.add_argument('--max_entro_B', type=float, help = 'the maximum entropy for B')
    parser.add_argument('--debug', action='store_true', help='flag for debug mode with more printouts')
    parser.add_argument('--check_daylight', action='store_true', help='flag for check daylight of the sample, will only inlcude tiles that has timestamp that is in daylight time')
    parser.add_argument('--tr_val_split', type=float, help='flag for spliting the samples into train and valid with given raio')
    parser.add_argument('--nameA', help='the output file name for A')
    parser.add_argument('--nameB', help='the output file name for B')
    parser.add_argument('--single_ds', action='store_true', help='flag for generating list for only single data set') 
    
    
    args = parser.parse_args()
    
    DEBUG = args.debug
    
    if DEBUG:
        logging.getLogger().setLevel(logging.DEBUG)
        
    tr_val_split = args.tr_val_split


    root_dir = args.root_dir if args.root_dir else None
    dirA = os.path.join(root_dir, args.dirA)   
    dirB = os.path.join(root_dir, args.dirB) if args.dirB else None
    

    entro_min['A'] = args.min_entro_A if args.min_entro_A else None   
    entro_min['B'] = args.min_entro_B if args.min_entro_B else None  
    entro_max['A'] = args.max_entro_A if args.max_entro_A else None   
    entro_max['B'] = args.max_entro_B if args.max_entro_B else None  
    
    print('>>>>>>>>>>> entro_min:', entro_min)    
    print('>>>>>>>>>>> entro_max:', entro_max)
      
    nameA = args.nameA if args.nameA is not None else sub_dirs['A'].split('/')[-1]
    nameB = args.nameB if args.nameB is not None else sub_dirs['B'].split('/')[-1]
    
    output_file_base = 'entro_A-{:0.2f}-{}_B-{:0.2f}-{}'.format(
                                                    0   if entro_min['A'] is None else entro_min['A'], 
                                                   'na' if entro_max['A'] is None else "{:0.2f}".format(entro_max['A']),
                                                    0   if entro_min['B'] is None else entro_min['B'],
                                                   'na' if entro_max['B'] is None else "{:0.2f}".format(entro_max['B']) )
    
    if args.single_ds:
        process_single_dir(dirA, nameA, output_file_base, args.check_daylight)
    else:
        assert dirB, "must have pairs of sub dir"
        process_paired_dir(dirA, dirB, nameA, nameB, output_file_base, args.check_daylight)
        


