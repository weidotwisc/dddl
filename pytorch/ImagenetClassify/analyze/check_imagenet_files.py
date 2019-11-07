# check file
import os

filepath = '/dccstor/watson-vision/datasets/imagenet/brb/files_for_0.5'
train_file = 'brb.train0.5'  # n15091669/n15091669_9296.JPEG 21827
val_file = 'brb.val0.5'

i = 0
with open(os.path.join(filepath, val_file), 'r') as f:
    for l in f:
        i += 1
        if i%1000 == 0:
            print(i, l)

print(i)