#!/bin/bash
which python

export RANK=${PMIX_RANK}                             #torch.distributed

echo starting rank ${PMIX_RANK} 

# save rank 0 to standard output
if [ ${RANK} = "0" ]; then
  python classify/train.py --config classify/configs/summit.yaml --world-size 6 --rank 0 > output/run-single0.log
#elif [ ${RANK} = "1" ]; then
#  python classify/train.py --config classify/configs/summit.yaml --world-size 2 --rank 1 > output/run-single1.log
else
  python classify/train.py --config classify/configs/summit.yaml --world-size 6 --rank ${RANK} > output/run-single${RANK}.log
fi 
