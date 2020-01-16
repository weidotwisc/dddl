#!/bin/bash

base_dir=/mnt/glusterfs/GVolDist1/PAIRS/image_map/
data_dir=/mnt/glusterfs/GVolDist1/PAIRS/TX_2/AU_entro_182/
machine=d1
date_str=`date +%m%d`
model_name=pairs_cyclegan_AU_entro_final_step_182_${machine}_${date_str}

python=/mnt/nfs/nfsshare/user_homes/ruizhang/miniconda/envs/pt_11/bin/python


nohup $python  ${base_dir}train.py \
                              --dataroot ${data_dir} \
                              --gpu_ids 0,1,2,3 \
                              --batch_size 4 \
                              --name ${model_name}\
                              --lr 0.0002 \
                              --netG resnet_9blocks \
                              --data_type pairs \
                              --serial_batches \
                              --model cycle_gan_final_step \
                              --lambda_identity 0 \
                              --lambda_map_fea 0 \
                              --input_nc 3 --output_nc 3 \
                              --display_ncols 3 \
                              --preprocess None --no_flip \
                              --checkpoints_dir /mnt/glusterfs/GVolDist1/PAIRS/checkpoints/ \
                              --display_port 8098 \
    > ${base_dir}/logs/logs/${model_name}.logs 2>&1 &
    
tail -f ${base_dir}/logs/logs/${model_name}.logs 
 