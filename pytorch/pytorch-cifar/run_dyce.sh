#!/usr/bin/env bash
if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    echo "You can set DLCOMM_HOME by"
    echo "source dddl.profile"
    exit 1
fi
if [ $# -ne 6 ]; then 
    echo "illegal number of parameters"
    echo "$0 model_name sync_mode batch_size lr epochs eval_epochs"
    exit 1
fi



model=$1
sync=$2
bs=$3
lr=$4
epoch=$5
eval_epochs=$6
export OMP_NUM_THREADS=4
export DLCOMM_HALF="TRUE"
export DLCOMM_RAND="TRUE"
export IFNAME=ens1f0

rm -fr log.stdout
rm -fr log.stderr
time mpirun -mca btl_tcp_if_include $IFNAME --prefix $MPI_HOME \
-x OMP_NUM_THREADS -x NCCL_IB_DISABLE=1 -x NCCL_SOCKET_IFNAME=$IFNAME \
-x DLCOMM_HALF -x DLCOMM_RAND   -x PATH -x LD_LIBRARY_PATH --host d5 -n 4 \
--oversubscribe \
python main_clean.py  --bs $bs --lr $lr --syncmode $sync --epochs $epoch  --model $model --eval_epochs $eval_epochs \
> >(tee -a log.stdout) 2> >(tee -a log.stderr >&2) 


