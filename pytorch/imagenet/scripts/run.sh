#!/usr/bin/env bash
if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi
if [ $# -ne 3 ]; then 
    echo "illegal number of parameters"
    echo "$0 model_name lr epochs "
    exit 1
fi
model=$1
lr=$2
epochs=$3

{ time python main.py -a $model --lr $lr --epochs $epochs --worker 15 /mnt/nfs/d3nvme0/userhomes/weiz/pyt_imagenet_data ; } > >(tee -a log.stdout) 2> >(tee -a log.stderr >&2) 
