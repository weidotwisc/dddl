if [ $# -ne 3 ]; then 
    echo "illegal number of parameters"
    echo "$0 model_name sync_mode batch_size"
    exit 1
fi


export OMP_NUM_THREADS=4




mkdir -p ./stats

jobid=$1
sync=$2
bs=$3

lr=0.1
epoch=1
export DLCOMM_HALF="TRUE"
export DLCOMM_RAND="TRUE"

(time mpirun -x DDL_OPTIONS="-mode b:4x4" -x OMP_NUM_THREADS -x DLCOMM_HALF -x DLCOMM_RAND  -x PATH -x LD_LIBRARY_PATH --host d4,d9 -n 16 --oversubscribe  -x NCCL_IB_DISABLE=1  python main_weiz.py  --bs $bs --lr $lr --syncmode $sync --epochs $epoch  --model $jobid > $jobid.stdout) &> $jobid.stderr

