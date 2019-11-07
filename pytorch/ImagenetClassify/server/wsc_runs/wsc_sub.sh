#!/bin/bash
if [[ $(hostname -s) = *summit* || $(hostname -s) = sierra*  || $(hostname -s) = lassen* ]]; then
  NGPUS=4
else
  NGPUS=6
fi

NNODES=${1:-1}
# run_script=server/wsc_runs/run_blresnext101_64x4d.sh
# config_file=classify/configs/blresnext101_64x4d.yaml 
# log_file=output/blresnext101_64x4d_log.txt 

run_script=server/wsc_runs/run_blresnext101_32x8d.sh
config_file=classify/configs/blresnext101_32x8d.yaml 
log_file=output/blresnext101_32x8d_log.txt 

# Generate helper run script (Executed by individual ranks)
cat << EOF > ${run_script}
#!/bin/bash
# echo 'setting up pytorch environment'
# conda activate imagenet
which python

# export LD_LIBRARY_PATH=/usr/local/cuda-9.2/lib64:$LD_LIBRARY_PATH

if [[ \$(hostname -s) = sierra*  || \$(hostname -s) = lassen* ]]; then
  echo 'use sierra or lassen ip reading configuration'
  MASTER_IP=\$(cat /etc/hosts | grep \${MASTER_HOSTNAME}-hsi | awk '{print \$1}')
  MY_IP=\$(ifconfig hsi0 | head -n 2 | tail -n 1 | awk '{print \$2}')
elif [[ \$(hostname --fqdn) = *summit* ]]; then
  echo 'use summit ip reading configuration'
  MASTER_IP=\$(cat /etc/hosts | grep \${MASTER_HOSTNAME}.summit | awk '{print \$1}')
  MY_IP=\$(ifconfig ib0 | head -n 2 | tail -n 1 | awk '{print \$2}')
else
  echo 'use default ip reading configuration'
  x=\$(host \$MASTER_HOSTNAME | awk {'print \$4'})
  MASTER_IP=\$(echo \$x | awk -F. -v OFS=. '{$'2'="10"; print }')
  MY_IP=\$(ifconfig ib0 | head -n 2 | tail -n 1 | awk '{print \$2}')
fi

let cudevice=\${PMIX_RANK}%\${NGPUS}
export MASTER_ADDR=\${MASTER_IP}                      #torch.distributed
export MASTER_PORT="12356"                            #torch.distributed
export WORLD_SIZE=\${NRANKS}                          #torch.distributed
export RANK=\${PMIX_RANK}                             #torch.distributed

echo starting rank \${PMIX_RANK} on GPU \$cudevice master ip \${MASTER_IP} my ip \${MY_IP} 

# save rank 0 to standard output
if [ \${RANK} = "0" ]; then
  python classify/train.py --config ${config_file} --world-size \${WORLD_SIZE} --rank \${RANK} --master_ip \${MASTER_ADDR} --port \${MASTER_PORT} > ${log_file}
else
  python classify/train.py --config ${config_file} --world-size \${WORLD_SIZE} --rank \${RANK} --master_ip \${MASTER_ADDR} --port \${MASTER_PORT}
fi 

EOF


# Submit LSF script (runs on the job launch node)
cat << EOF | bsub 
#BSUB -e output/dl_test.err
#BSUB -o output/dl_test.out
#BSUB -nnodes $NNODES
#BSUB -W 120
##BSUB -core_isolation y
##BSUB -U huiwugsa_1925
#---------------------------------------

export NGPUS=$NGPUS
export RANKS_PER_GPU=1
let NRANKS=\$NGPUS*$NNODES*\${RANKS_PER_GPU}
export NRANKS
export MASTER_HOSTNAME=\$(cat \${LSB_DJOB_RANKFILE} | tail -n +2 | sort -V | head -n 1)
     
/opt/ibm/spectrum_mpi/jsm_pmix/bin/jsrun --rs_per_host 1 --nrs ${NNODES} \
     --gpu_per_rs ${NGPUS} --tasks_per_rs ${NGPUS} \
     --bind none --launch_distribution packed -DCUDA_VISIBLE_DEVICES \
     bash ${run_script} 

# /opt/ibm/spectrum_mpi/jsm_pmix/bin/jsrun --rs_per_host 1 --nrs $NNODES --gpu_per_rs \$NGPUS --tasks_per_rs \$NGPUS --bind none --launch_distribution packed -DCUDA_VISIBLE_DEVICES bash ${run_script}
    
      
EOF
