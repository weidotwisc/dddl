#!/usr/bin/bash
# $1 chkpt tars path
# $2 starting itration
# $3 how many epochs to eval, assuming we eval each epoch
# $4 output file
function evalModel {
    chkpt_path=$1
    start_itr=$2
    epochN=$3
    outputFile=$4
    gpuid=$5
    for((i=0;i<$epochN;i=i+1))
    do
	working_itr=$((start_itr*(i+1)))
	chkpt_file=${chkpt_path}/chkpt${working_itr}.tar
	evallistfiles="/mnt/glusterfs/GVolStrp1/IMAGENET_1k_RAW/cs_listvalfiles.txt"
	bs=32
	iterN=1568
	cmd="python ./pyt_u_app_rob.py eval $chkpt_file $evallistfiles $bs $iterN $gpuid"
	$cmd >> $outputFile
    done
    # cmd="python ./pyt_u_app_rob.py eval ~/dddl/pytorch/imagenet_resnet/bikinie/8gpu_bs32/CHECKPOINTS/chkpt100000.25.tar /mnt/glusterfs/GVolStrp1/IMAGENET_1k_RAW/cs_listvalfiles.txt 64 784

} 
parentPath="/mnt/glusterfs/GVolStrp1/userhomes/weiz/dddl/pytorch/imagenet_resnet/bikinie/proper"

mkdir -p ./logs
# evalModel ${parentPath}/8gpu_bs32_epoch64_syncmode3/CHECKPOINTS 5000 64 ./logs/8gpu_bs32_epoch64_syncmode3.eval.log 0 &
# evalModel ${parentPath}/8gpu_bs32_epoch64_syncmode8/CHECKPOINTS 5000 64 ./logs/8gpu_bs32_epoch64_syncmode8.eval.log 1 &
# evalModel ${parentPath}/8gpu_bs32_epoch90_syncmode3/CHECKPOINTS 5000 90 ./logs/8gpu_bs32_epoch90_syncmode3.eval.log 2 &
# evalModel ${parentPath}/8gpu_bs32_epoch90_syncmode8/CHECKPOINTS 5000 90 ./logs/8gpu_bs32_epoch90_syncmode8.eval.log 3 &
# evalModel ${parentPath}/16gpu_bs32_epoch64_syncmode3/CHECKPOINTS 2500 64 ./logs/16gpu_bs32_epoch64_syncmode3.eval.log 4 &
# evalModel ${parentPath}/16gpu_bs32_epoch64_syncmode8/CHECKPOINTS 2500 64 ./logs/16gpu_bs32_epoch64_syncmode8.eval.log 5 &
# evalModel ${parentPath}/16gpu_bs32_epoch90_syncmode3/CHECKPOINTS 2500 90 ./logs/16gpu_bs32_epoch90_syncmode3.eval.log 6 &
# evalModel ${parentPath}/16gpu_bs32_epoch90_syncmode8/CHECKPOINTS 2500 90 ./logs/16gpu_bs32_epoch90_syncmode8.eval.log 7 &

# evalModel ${parentPath}/32gpu_bs32_epoch90_syncmode3/CHECKPOINTS 1250 90 ./logs/32gpu_bs32_epoch90_syncmode3.eval.log 0 &
# evalModel ${parentPath}/32gpu_bs32_epoch90_syncmode8/CHECKPOINTS 1250 90 ./logs/32gpu_bs32_epoch90_syncmode8.eval.log 1 &
# evalModel ${parentPath}/32gpu_bs32_epoch64_syncmode3/CHECKPOINTS 1250 64 ./logs/32gpu_bs32_epoch64_syncmode3.eval.log 2 &
#evalModel ${parentPath}/32gpu_bs32_epoch64_syncmode8/CHECKPOINTS 1250 64 ./logs/32gpu_bs32_epoch64_syncmode8.eval.log 3 &
#evalModel ${parentPath}/32gpu_bs32_epoch90_syncmode8_rand/CHECKPOINTS 1250 90 ./logs/32gpu_bs32_epoch90_syncmode8_rand.eval.log 1 &
#evalModel ${parentPath}/32gpu_bs32_epoch90_syncmode7/CHECKPOINTS 1250 90 ./logs/32gpu_bs32_epoch90_syncmode7.eval.log 1 &
#evalModel ${parentPath}/32gpu_bs32_epoch90_syncmode8_rand_run3_randfixed/CHECKPOINTS 1250 90 ./logs/32gpu_bs32_epoch90_syncmode8_rand_run4_randfixed.eval.log 7 
evalModel ${parentPath}/32gpu_bs32_epoch90_syncmode7_rand/CHECKPOINTS 1250 90 ./logs/32gpu_bs32_epoch90_syncmode7_rand.eval.log 7 

wait
