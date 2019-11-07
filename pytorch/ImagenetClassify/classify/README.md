# 

## Training and classifying imagenet22k 

`main_imagenet_filelist.py` reads imagenet22k from filelist 

command line examples for classifying imagenet22k:

```

conda deactivate && conda activate imagenet && cd ~/workspace/ImagenetClassify/
python classify/main_imagenet_filelist.py --arch resnext101_32x8d_wsl --workers 96 --batch-size 256 --save resnext101_32x8d_wsl --epochs 17 ~/dataset/imagenet
python classify/main_imagenet_filelist.py --arch resnet50 --pretrained --workers 96 --batch-size 1024 --save resnet50 --epochs 22 ~/dataset/imagenet
python classify/main_imagenet_filelist.py --arch resnet50 --pretrained --workers 96 --batch-size 1024 --save resnet50 --lr_decay finetune-epoch0 --epochs 22 ~/dataset/imagenet

```