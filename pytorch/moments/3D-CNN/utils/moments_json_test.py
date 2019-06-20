from __future__ import print_function, division
import os
import sys
import json
import pandas as pd
import collections
from collections import defaultdict


def convert_csv_to_dict(csv_path, subset):
    data = pd.read_csv(csv_path, delimiter=' ', header=None)
    keys = []
    key_labels = []
    for i in range(data.shape[0]):
        row = data.ix[i, :]
        slash_rows = data.ix[i, 0].split('/')
        class_name = slash_rows[0]
        basename = slash_rows[1].split('.')[0]
        
        keys.append(basename)
        key_labels.append(class_name)
        
    database = defaultdict(list)
    for i in range(len(keys)):
        key = keys[i]
        temp_dict = {}
        temp_dict['subset'] = subset
        label = key_labels[i]
        temp_dict['annotations'] = {'label': label}
        database[key].append(temp_dict)
        
    print(database)
    '''print(len(database))
    print(database)
    print(len(key_list))
    duplicates = [item for item, count in collections.Counter(key_list).items() if count > 1]
    print(len(list(set(key_list))))
    print(len(duplicates))
    print(duplicates[0])'''
    
    return database

if __name__ == '__main__':
    csv_dir_path = sys.argv[1]
    train_csv_path = os.path.join(csv_dir_path, 'training_moments.txt')

    train_database = convert_csv_to_dict(train_csv_path, 'training')
