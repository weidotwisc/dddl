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

lr=0.7
epoch=20
export DLCOMM_HALF="TRUE"
export DLCOMM_RAND="TRUE"

(time mpirun -mca btl_tcp_if_include ens3f1 --prefix $MPI_HOME -x DDL_OPTIONS="-mode b:4x4" -x OMP_NUM_THREADS -x DLCOMM_HALF -x DLCOMM_RAND -x NCCL_IB_DISABLE=1  -x PATH -x LD_LIBRARY_PATH --host d9,d10 -n 16 --oversubscribe  -x NCCL_IB_DISABLE=1  python main_weiz.py  --bs $bs --lr $lr --syncmode $sync --epochs $epoch  --model $jobid > $jobid.stdout) &> $jobid.stderr

