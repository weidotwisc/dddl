#!/usr/bin/env bash
if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi
if [ $# -ne 6 ]; then 
    echo "illegal number of parameters"
    echo "$0 model_name syncmode batch_size accumulation_steps lr epochs "
    exit 1
fi

model=$1
syncmode=$2
bs=$3
a_s=$4
lr=$5
epochs=$6
export OMP_NUM_THREADS=4
export DLCOMM_HALF="TRUE"
export DLCOMM_RAND="TRUE"


rm -fr log.stdout
rm -fr log.stderr
{ time mpirun -mca btl_tcp_if_include ens3f1 --prefix $MPI_HOME \
-x OMP_NUM_THREADS -x NCCL_IB_DISABLE=1 \
-x DLCOMM_HALF -x DLCOMM_RAND   -x PATH -x LD_LIBRARY_PATH --host d4,d5 -n 16 \
--oversubscribe \
python main_dddl.py  -a $model --batch-size $bs --accumulation_steps ${a_s} --lr $lr \
--syncmode $syncmode --epochs $epochs  --warmup 5 \
/mnt/nfs/d3nvme0/userhomes/weiz/pyt_imagenet_data ; } \
> >(tee -a log.stdout) 2> >(tee -a log.stderr >&2) 
