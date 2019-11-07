#!/bin/bash
# set -x
# source /home/$USER/anaconda3/etc/profile.d/conda.sh
#echo 'setting up pytorch environment'
# conda info --envs
# conda activate wml
#export LD_LIBRARY_PATH=/usr/local/cuda-9.2/lib64:/opt/ibm/xlf/16.1.1/lib:/opt/ibm/lib:/opt/ibm/xlC/16.1.1/lib:/opt/ibm/spectrum_mpi/lib:/opt/ibm/spectrumcomputing/lsf/10.1/linux3.10-glibc2.17-ppc64le-csm/lib:/usr/local/cuda/lib64::/home/huiwugsa/.conda/envs/imagenet/cuda/lib::/home/huiwugsa/.conda/envs/imagenet/lib/python3.6/site-packages/tensorflow
#env | grep LD_LIBRARY_PATH

if [[ $(hostname -s) = sierra*  || $(hostname -s) = lassen* ]]; then
  MASTER_IP=$(cat /etc/hosts | grep ${MASTER_HOSTNAME}-hsi | awk '{print $1}')
  MY_IP=$(ifconfig hsi0 | head -n 2 | tail -n 1 | awk '{print $2}')
else
  x=$(host $MASTER_HOSTNAME | awk {'print $4'})
  MASTER_IP=$(echo $x | awk -F. -v OFS=. '{$'2'="10"; print }')
  MY_IP=$(ifconfig ib0 | head -n 2 | tail -n 1 | awk '{print $2}')
fi

let cudevice=${PMIX_RANK}%${NGPUS}
export MASTER_ADDR=${MASTER_IP}                      #torch.distributed
export MASTER_PORT="12356"                           #torch.distributed
export WORLD_SIZE=${NRANKS}                          #torch.distributed
export RANK=${PMIX_RANK}                             #torch.distributed

echo starting rank ${PMIX_RANK} on GPU $cudevice master ip ${MASTER_IP} my ip ${MY_IP} 
which python

if [ ${RANK} = "0" ]; then
  python classify/test_speed_wsc.py --config classify/configs/config_wsc_poly_32x16d.yaml --world-size ${WORLD_SIZE} --rank ${RANK} --master_ip ${MASTER_ADDR} --port ${MASTER_PORT} > output/run_32x16d_${WORLD_SIZE}_${RANK}_cont2.txt 
else
  python classify/test_speed_wsc.py --config classify/configs/config_wsc_poly_32x16d.yaml --world-size ${WORLD_SIZE} --rank ${RANK} --master_ip ${MASTER_ADDR} --port ${MASTER_PORT}
fi 

