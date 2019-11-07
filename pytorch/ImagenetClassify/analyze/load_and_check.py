import sys
import os
import logging
from classify.utils import ImageFilelist
import torch
import torchvision.transforms as transforms

from torch.utils.data.dataloader import default_collate

def filter_collate(batch):
    batch = list(filter(lambda x: x is not None, batch))
    return default_collate(batch)


image_root = '/dccstor/watson-vision/datasets/imagenet/images'

if __name__ == "__main__":

    if len(sys.argv) > 1:
        split = sys.argv[0]
    else:
        split = 'train'

    flist = "/dccstor/foodvr1/dataset/imagenet/brb.{}0.5".format(split)
    dset = ImageFilelist(root=image_root, flist=flist)

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    train_loader = torch.utils.data.DataLoader(
        ImageFilelist(root=image_root, flist=flist,
                transform= transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])),
        batch_size=64, shuffle=True,
        num_workers=4, pin_memory=True,
        collate_fn=filter_collate)

    for i, (images, target) in enumerate(train_loader):
        print(i, len(images))
        images = images.cuda()
        target = target.cuda()

# previously crashed image file
# /dccstor/watson-vision/datasets/imagenet/images/n10175248/n10175248_583.JPEG