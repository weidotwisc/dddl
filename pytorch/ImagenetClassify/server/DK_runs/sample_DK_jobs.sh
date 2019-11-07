

# First set of script for running parallel jobs 


49422, d3
nohup python -u classify/main_imagenet22k.py --dist-url 'tcp://192.168.143.77:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 4 --rank 0 --arch resnext101_32x8d_wsl --pretrained --workers 96 --batch-size 256  --lr_decay poly --resume output/exp-resnext101_32x8d_wsl-20190809-115211/checkpoint.pth.tar --save resnext101_32x8d_wsl ~/dataset/imagenet &> log/TEST-p2.rank0_continued.txt &


30755 d4
nohup python -u classify/main_imagenet22k.py --dist-url 'tcp://192.168.143.78:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 2 --rank 0 --arch resnext101_32x8d_wsl --pretrained --workers 96 --batch-size 256  --lr_decay poly --resume output/exp-temp-20190814-135123/checkpoint.pth.tar --save resnext101_32x8d_wsl_e25_resume ~/dataset/imagenet &> log/TEST-p2.rank0_e25_resume.txt &

61035 d10
nohup python -u classify/main_imagenet22k.py --dist-url 'tcp://192.168.143.78:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 2 --rank 1 --arch resnext101_32x8d_wsl --pretrained --workers 96 --batch-size 256  --lr_decay poly --resume output/exp-temp-20190814-135123/checkpoint.pth.tar --save resnext101_32x8d_wsl_e25_resume ~/dataset/imagenet &> log/TEST-p2.rank1_e25_resume.txt &


22619, d5
nohup python -u classify/main_imagenet22k.py --dist-url 'tcp://192.168.143.77:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 4 --rank 2 --arch resnext101_32x8d_wsl --pretrained --workers 96 --batch-size 256  --lr_decay poly --resume output/exp-resnext101_32x8d_wsl-20190809-115211/checkpoint.pth.tar ~/dataset/imagenet &> log/TEST-p2.rank2_continued.txt &


53369, d6
nohup python -u classify/main_imagenet22k.py --dist-url 'tcp://192.168.143.77:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 4 --rank 3 --arch resnext101_32x8d_wsl --pretrained --workers 96 --batch-size 256  --lr_decay poly --resume output/exp-resnext101_32x8d_wsl-20190809-115211/checkpoint.pth.tar ~/dataset/imagenet &> log/TEST-p2.rank3_continued.txt &
```

# run validation script from scratch 

```
python -u classify/main_imagenet22k.py --dist-url 'tcp://192.168.143.87:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 1 --rank 0 --arch resnext101_32x8d_wsl --workers 96 --batch-size 256 --resume output/exp-temp-20190814-135123/checkpoint.pth.tar --save resnext101_32x8d_wsl_validation --evaluate ~/dataset/imagenet


python -u classify/main_imagenet22k.py --arch resnext101_32x8d_wsl --workers 96 --batch-size 256 --resume output/exp-resnext101_32x8d_wsl_e25_resume-20190816-155739/checkpoint.pth.tar --save resnext101_32x8d_wsl_validation --evaluate --data ~/dataset/imagenet

192.168.143.87

```


```



kill -9 $(nvidia-smi | sed -n 's/|\s*[0-9]*\s*\([0-9]*\)\s*.*/\1/p' | sort | uniq | sed '/^$/d')


One node parallel processes:
CUDA_VISIBLE_DEVICES=5,6,7 python -u classify/main_imagenet_with22k.py --dist-url 'tcp://192.168.143.78:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 2 --rank 0 --arch resnet152 --pretrained --workers 96 --batch-size 192  ~/dataset/imagenet


CUDA_VISIBLE_DEVICES=5,6,7 python -u classify/main_imagenet_with22k.py --dist-url 'tcp://192.168.143.78:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 2 --rank 0 --arch resnet152 --pretrained --workers 96 --batch-size 192  ~/dataset/imagenet


Debugging multi-node parallel processes:
CUDA_VISIBLE_DEVICES=5,6,7 python -u classify/main_imagenet_with22k.py --dist-url 'tcp://192.168.143.78:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 2 --rank 0 --arch resnet152 --pretrained --workers 96 --batch-size 192  ~/dataset/imagenet


CUDA_VISIBLE_DEVICES=5,6,7 python -u classify/main_imagenet_with22k.py --dist-url 'tcp://192.168.143.78:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 2 --rank 1 --arch resnet152 --pretrained --workers 96 --batch-size 192  ~/dataset/imagenet


python -u classify/main_imagenet_with22k.py -a resnet152 --pretrained --batch-size 512 --epochs 30 --workers 10 --dist-url 'tcp://192.168.143.78:5001' --dist-backend 'nccl' --world-size 2 --rank 0 --multiprocessing-distributed ~/dataset/imagenet/
python -u classify/main_imagenet_with22k.py -a resnet152 --pretrained --batch-size 512 --epochs 30 --workers 10 --dist-url 'tcp://192.168.143.78:5001' --dist-backend 'nccl' --world-size 2 --rank 1 --multiprocessing-distributed ~/dataset/imagenet/


python classify/main_imagenet_with22k.py --dist-url 'tcp://192.168.143.94:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 2 --rank 0 --arch resnet152 --pretrained --workers 96 --batch-size 512  ~/dataset/imagenet


python classify/main_imagenet_with22k.py --dist-url 'tcp://192.168.143.94:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 2 --rank 1 --arch resnet152 --pretrained --workers 96 --batch-size 512  ~/dataset/imagenet 


python classify/main_imagenet_with22k.py --dist-url 'tcp://192.168.143.94:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 2 --rank 1 --arch resnet152 --pretrained --workers 96 --batch-size 512  ~/dataset/imagenet &> log/TEST-p0.out.txt &  


python classify/main_imagenet_with22k.py --dist-url 'tcp://192.168.143.94:5001' --dist-backend 'nccl' --multiprocessing-distributed --world-size 3 --rank 2 --arch resnet152 --pretrained --workers 96 --batch-size 512  ~/dataset/imagenet &> log/TEST-p2.out.txt &

```


# run sample jobs using the scripts for all_reduce

# on one node 
conda deactivate && conda activate imagenet && cd ~/workspace/ImagenetClassify
export NCCL_SOCKET_IFNAME=enp11s0f1
export NCCL_IB_DISABLE=1

CUDA_VISIBLE_DEVICES=0 nohup python -u classify/train.py &> output/test_bl.txt &
CUDA_VISIBLE_DEVICES=1 nohup python -u classify/train.py &> output/test_bl.txt &

CUDA_VISIBLE_DEVICES=1,2 nohup python -u classify/test_speed2.py --world-size 2 --rank 0 --port 5002 &> output/speed_test_rank0_world2.txt &
CUDA_VISIBLE_DEVICES=1,2 nohup python -u classify/test_speed2.py --world-size 2 --rank 1 --port 5002 &> output/speed_test_rank1_world2.txt &

CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 4 --rank 0 --port 5003 &> output/speed_test_rank0_world4.txt &
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 4 --rank 1 --port 5003 &> output/speed_test_rank1_world4.txt &
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 4 --rank 2 --port 5003 &> output/speed_test_rank2_world4.txt &
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 4 --rank 3 --port 5003 &> output/speed_test_rank3_world4.txt &

nohup python -u classify/train.py --world-size 8 --rank 0 &> output/test_bl_rank0_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 1 &> output/test_bl_rank1_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 2 &> output/test_bl_rank2_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 3 &> output/test_bl_rank3_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 4 &> output/test_bl_rank4_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 5 &> output/test_bl_rank5_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 6 &> output/test_bl_rank6_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 7 &> output/test_bl_rank7_world8.txt &

nohup python -u classify/train.py --world-size 8 --rank 0 --config classify/configs/blresnext101_64x4d.yaml &> output/blresnext101_64x4d_rank0_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 1 --config classify/configs/blresnext101_64x4d.yaml &> output/blresnext101_64x4d_rank1_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 2 --config classify/configs/blresnext101_64x4d.yaml &> output/blresnext101_64x4d_rank2_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 3 --config classify/configs/blresnext101_64x4d.yaml &> output/blresnext101_64x4d_rank3_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 4 --config classify/configs/blresnext101_64x4d.yaml &> output/blresnext101_64x4d_rank4_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 5 --config classify/configs/blresnext101_64x4d.yaml &> output/blresnext101_64x4d_rank5_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 6 --config classify/configs/blresnext101_64x4d.yaml &> output/blresnext101_64x4d_rank6_world8.txt &
nohup python -u classify/train.py --world-size 8 --rank 7 --config classify/configs/blresnext101_64x4d.yaml &> output/blresnext101_64x4d_rank7_world8.txt &

# on two nodes -- 4 GPU per node 

# node d2 
conda deactivate && conda activate imagenet && cd ~/workspace/ImagenetClassify
export NCCL_SOCKET_IFNAME=enp11s0f1
export NCCL_IB_DISABLE=1
export NODE_IP=127.0.0.1

CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 8 --rank 0 --master_ip $NODE_IP &> output/speed_test_rank0_world4x2.txt &
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 8 --rank 1 --master_ip $NODE_IP &> output/speed_test_rank1_world4x2.txt &
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 8 --rank 2 --master_ip $NODE_IP &> output/speed_test_rank2_world4x2.txt &
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 8 --rank 3 --master_ip $NODE_IP &> output/speed_test_rank3_world4x2.txt &

# node d3  
conda deactivate && conda activate imagenet && cd ~/workspace/ImagenetClassify
export NCCL_SOCKET_IFNAME=enp11s0f1
export NCCL_IB_DISABLE=1
export NODE_IP=192.168.143.76

CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 8 --rank 5 --master_ip $NODE_IP &> output/speed_test_rank5_world4x2.txt &
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 8 --rank 6 --master_ip $NODE_IP &> output/speed_test_rank6_world4x2.txt &
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 8 --rank 7 --master_ip $NODE_IP &> output/speed_test_rank7_world4x2.txt &
CUDA_VISIBLE_DEVICES=4,5,6,7 nohup python -u classify/test_speed2.py --world-size 8 --rank 8 --master_ip $NODE_IP &> output/speed_test_rank8_world4x2.txt &


# on two nodes -- 8 GPU per node 

# node d2 
ssh d4 << EOF 
conda deactivate && conda activate imagenet && cd ~/workspace/ImagenetClassify
export NCCL_SOCKET_IFNAME=enp11s0f1
export NCCL_IB_DISABLE=1
export NODE_IP=127.0.0.1
nohup python -u classify/test_speed2.py --world-size 32 --rank 0 --master_ip 127.0.0.1 &> output/speed_test_rank0_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 1 --master_ip 127.0.0.1 &> output/speed_test_rank1_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 2 --master_ip 127.0.0.1 &> output/speed_test_rank2_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 3 --master_ip 127.0.0.1 &> output/speed_test_rank3_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 4 --master_ip 127.0.0.1 &> output/speed_test_rank4_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 5 --master_ip 127.0.0.1 &> output/speed_test_rank5_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 6 --master_ip 127.0.0.1 &> output/speed_test_rank6_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 7 --master_ip 127.0.0.1 &> output/speed_test_rank7_world8x4.txt &
EOF

# node d3  
ssh d5 << EOF 
conda deactivate && conda activate imagenet && cd ~/workspace/ImagenetClassify
export NCCL_SOCKET_IFNAME=enp11s0f1
export NCCL_IB_DISABLE=1
export NODE_IP=192.168.143.78
nohup python -u classify/test_speed2.py --world-size 32 --rank 8 --master_ip 192.168.143.78 &> output/speed_test_rank8_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 9 --master_ip 192.168.143.78 &> output/speed_test_rank9_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 10 --master_ip 192.168.143.78 &> output/speed_test_rank10_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 11 --master_ip 192.168.143.78 &> output/speed_test_rank11_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 12 --master_ip 192.168.143.78 &> output/speed_test_rank12_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 13 --master_ip 192.168.143.78 &> output/speed_test_rank13_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 14 --master_ip 192.168.143.78 &> output/speed_test_rank14_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 15 --master_ip 192.168.143.78 &> output/speed_test_rank15_world8x4.txt &
EOF

# node d5 
ssh d7 << EOF  
conda deactivate && conda activate imagenet && cd ~/workspace/ImagenetClassify
export NCCL_SOCKET_IFNAME=enp11s0f1
export NCCL_IB_DISABLE=1
export NODE_IP=192.168.143.78
nohup python -u classify/test_speed2.py --world-size 32 --rank 16 --master_ip 192.168.143.78 &> output/speed_test_rank16_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 17 --master_ip 192.168.143.78 &> output/speed_test_rank17_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 18 --master_ip 192.168.143.78 &> output/speed_test_rank18_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 19 --master_ip 192.168.143.78 &> output/speed_test_rank19_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 20 --master_ip 192.168.143.78 &> output/speed_test_rank20_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 21 --master_ip 192.168.143.78 &> output/speed_test_rank21_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 22 --master_ip 192.168.143.78 &> output/speed_test_rank22_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 23 --master_ip 192.168.143.78 &> output/speed_test_rank23_world8x4.txt &
EOF

# node d6  
ssh d8 << EOF 
conda deactivate && conda activate imagenet && cd ~/workspace/ImagenetClassify 
export NCCL_SOCKET_IFNAME=enp11s0f1
export NCCL_IB_DISABLE=1
export NODE_IP=192.168.143.78
nohup python -u classify/test_speed2.py --world-size 32 --rank 24 --master_ip 192.168.143.78 &> output/speed_test_rank24_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 25 --master_ip 192.168.143.78 &> output/speed_test_rank25_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 26 --master_ip 192.168.143.78 &> output/speed_test_rank26_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 27 --master_ip 192.168.143.78 &> output/speed_test_rank27_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 28 --master_ip 192.168.143.78 &> output/speed_test_rank28_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 29 --master_ip 192.168.143.78 &> output/speed_test_rank29_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 30 --master_ip 192.168.143.78 &> output/speed_test_rank30_world8x4.txt &
nohup python -u classify/test_speed2.py --world-size 32 --rank 31 --master_ip 192.168.143.78 &> output/speed_test_rank31_world8x4.txt &
EOF

