#!/bin/bash

base_dir=../
data_dir=/mnt/glusterfs/GVolDist1/PAIRS/TX_2/AU_entro_182/
machine="d5_d6_d7_d8"
date_str=`date +%m%d`
model_name=weiz_pairs_cg_AU_e182_mf10_${machine}_${date_str}
export DLCOMM_HALF="FALSE"
export DLCOMM_RAND="TRUE"
mpirun -x DDL_OPTIONS="-mode b:4x4" -x DLCOMM_HALF -x DLCOMM_RAND  -x PATH -x \
LD_LIBRARY_PATH --host d5,d6,d7,d8 -n 16 --oversubscribe  -x NCCL_IB_DISABLE=1 \
    python ${base_dir}train_weiz.py \
                              --dataroot ${data_dir} \
                            --batch_size 1 \
                              --name ${model_name}\
                            --lr 0.0008 \
                              --netG resnet_9blocks \
                              --data_type pairs \
                              --serial_batches \
                              --model cycle_gan_final_step \
                              --lambda_identity 0 \
                            --lambda_map_fea 10 \
                              --input_nc 3 --output_nc 3 \
                              --display_ncols 3 \
                              --preprocess None --no_flip \
                              --checkpoints_dir /mnt/glusterfs/GVolDist1/PAIRS/checkpoints/ \
                            	--niter 7 \
                            	--niter_decay 7 \
                            	--sync_mode 3 \
                              --display_port 8098 
#    > ${base_dir}/logs/logs/${model_name}.logs 2>&1 &
    
# tail -f ${base_dir}/logs/logs/${model_name}.logs


