#!/usr/bin/env bash
if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi
rm -fr log.*
python main.py -a resnet50 --worker 15 --epochs 100 \
/mnt/nfs/d3nvme0/userhomes/weiz/pyt_imagenet_data \
> >(tee -a log.stdout) 2> >(tee -a log.stderr >&2) 