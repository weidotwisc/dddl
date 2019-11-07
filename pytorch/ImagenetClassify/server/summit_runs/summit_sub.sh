#!/bin/bash
NNODES=${1:-1}
NGPUS=6
run_script=server/summit_runs/run.sh
config_file=classify/configs/summit.yaml 
log_file=output/summit_log.txt 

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
cat > batch.job << EOF 
#BSUB -e output/dl_test.err
#BSUB -o output/dl_test.out
#BSUB -nnodes $NNODES
#BSUB -P CSC366
#BSUB -W 400
#BSUB -q killable 
##BSUB -alloc_flags gpumps
##BSUB -U huiwugsa_1925
##BSUB -core_isolation y
#---------------------------------------

export NGPUS=$NGPUS
export RANKS_PER_GPU=1
let NRANKS=$NGPUS*$NNODES
export NRANKS
export MASTER_HOSTNAME=\$(cat \${LSB_DJOB_RANKFILE} | tail -n +2 | sort -V | head -n 1)
     
echo ${NGPUS} \${NRANKS}
jsrun --gpu_per_rs 1 --tasks_per_rs 1 --rs_per_host ${NGPUS} --nrs \${NRANKS} \
      --bind none --launch_distribution packed -DCUDA_VISIBLE_DEVICES \
      bash ${run_script}     
      
EOF

#-----This part submits the script you just created--------------
bsub batch.job 
