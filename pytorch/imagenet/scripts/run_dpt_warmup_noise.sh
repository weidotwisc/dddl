#!/usr/bin/env bash
if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi
if [ $# -ne 5 ]; then 
    echo "illegal number of parameters"
    echo "$0 model_name accumulation_steps lr epochs noise_sigma"
    exit 1
fi
model=$1
a_s=$2
lr=$3
epochs=$4
noise=$5
rm -fr log.*
{ time python main.py -a $model --worker 15 --epochs $epochs \
--accumulation_steps $a_s --lr $lr --warmup 5 --noise $noise \
/mnt/nfs/d3nvme0/userhomes/weiz/pyt_imagenet_data ; } \
> >(tee -a log.stdout) 2> >(tee -a log.stderr >&2) 
