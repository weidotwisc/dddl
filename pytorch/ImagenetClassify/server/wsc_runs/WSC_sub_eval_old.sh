#!/bin/bash
if [[ $(hostname -s) = sierra*  || $(hostname -s) = lassen* ]]; then
  NGPUS=4
else
  NGPUS=6
fi

bs=128
shuffle=1
epochs=5
latent_dim=3
distribution='normal'
mean=0
std=1
gen=0
#0.843 includes 500 frames from the last run
split=0.843
shuffle_cm=1
file_type=${2:-npy}
workers=0
NNODES=${1:-1}
np=$(( $NNODES * $NGPUS ))
num_files=100
num_time_samples=10
backend=nccl
#data_dir=/gpfs/wscgpfs02/us0j0855/splash_run4/distanceMatrices/kras1_npy_fpf
data_dir=/gpfs/wscgpfs02/us0j0855/splash_run4/distanceMatrices/kras1_tfrecord
file_list=filenameListFull.txt

#exit 1
# Generate helper run script (Executed by individual ranks)
cat << EOF > server/WSC_runs/run_poly.sh
#!/bin/bash
# set -x
# source /home/\$USER/anaconda3/etc/profile.d/conda.sh
#echo 'setting up pytorch environment'
# conda info --envs
# conda activate wml
#export LD_LIBRARY_PATH=/usr/local/cuda-9.2/lib64:$LD_LIBRARY_PATH
#env | grep LD_LIBRARY_PATH

if [[ \$(hostname -s) = sierra*  || \$(hostname -s) = lassen* ]]; then
  MASTER_IP=\$(cat /etc/hosts | grep \${MASTER_HOSTNAME}-hsi | awk '{print \$1}')
  MY_IP=\$(ifconfig hsi0 | head -n 2 | tail -n 1 | awk '{print \$2}')
else
  x=\$(host \$MASTER_HOSTNAME | awk {'print \$4'})
  MASTER_IP=\$(echo \$x | awk -F. -v OFS=. '{$'2'="10"; print }')
  MY_IP=\$(ifconfig ib0 | head -n 2 | tail -n 1 | awk '{print \$2}')
fi

let cudevice=\${PMIX_RANK}%\${NGPUS}
export MASTER_ADDR=\${MASTER_IP}                      #torch.distributed
export MASTER_PORT="12356"                           #torch.distributed
export WORLD_SIZE=\${NRANKS}                          #torch.distributed
export RANK=\${PMIX_RANK}                             #torch.distributed

echo starting rank \${PMIX_RANK} on GPU \$cudevice master ip \${MASTER_IP} my ip \${MY_IP} 
which python

if [ \${RANK} = "0" ]; then
  python classify/test_speed_wsc.py --config classify/configs/config_wsc_resnet152.yaml --world-size \${WORLD_SIZE} --rank \${RANK} --master_ip \${MASTER_ADDR} --port \${MASTER_PORT} > output/run_resnet152\${WORLD_SIZE}_\${RANK}.txt 
else
  python classify/test_speed_wsc.py --config classify/configs/config_wsc_resnet152.yaml --world-size \${WORLD_SIZE} --rank \${RANK} --master_ip \${MASTER_ADDR} --port \${MASTER_PORT}
fi 

EOF

if [[ $(hostname -s) = sierra*  || $(hostname -s) = lassen* ]]; then
  export LLNL_BSUB_OPT="-G guests -q pbatch"
  if [[ $NGPUS = 6 ]]; then
    >&2 echo "Warning: are you sure you want to use NGPUS=$NGPUS"?
  fi
fi
if [[ ! -z "$DEPEND" ]]; then
    OPT_DEPEND="-w ended($DEPEND)"
fi

# Submit LSF script (runs on the job launch node)
cat << EOF | bsub ${OPT_DEPEND} ${LLNL_BSUB_OPT}
#BSUB -nnodes $NNODES
#BSUB -W 4320
#BSUB -U huiwugsa_1921
#BSUB -e output/dl_test%J.err
#BSUB -o output/dl_test%J.out
#BSUB -core_isolation y
export NGPUS=$NGPUS
export RANKS_PER_GPU=1
let NRANKS=\$NGPUS*$NNODES*\${RANKS_PER_GPU}
export NRANKS

# mkdir -p outputs

export MASTER_HOSTNAME=\$(cat \${LSB_DJOB_RANKFILE} | tail -n +2 | sort -V | head -n 1)
if [[ \$(hostname -s) = sierra*  || \$(hostname -s) = lassen* ]]; then
  export PATH=/g/g90/\${USER}/anaconda3/bin:\$PATH
fi
# export output="outputs/aae-bs-$bs-shuffle-$shuffle-epochs-$epochs-latent-$latent_dim-distribution-$distribution-mean-$mean-std-$std-shuffle-cm-$shuffle_cm-split-$split-\${LSB_BATCH_JID}"

export LD_LIBRARY_PATH=/opt/ibm/spectrum_mpi/lib:\$LD_LIBRARY_PATH
/opt/ibm/spectrum_mpi/jsm_pmix/bin/jsrun --rs_per_host 1 --nrs $NNODES --gpu_per_rs \$NGPUS --tasks_per_rs \$NGPUS --bind none --launch_distribution packed -DCUDA_VISIBLE_DEVICES bash server/WSC_runs/run_poly.sh
EOF
