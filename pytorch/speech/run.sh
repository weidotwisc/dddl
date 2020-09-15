# if [ $# -ne 2 ]; then 
#     echo "illegal number of parameters"
#     echo "$0 sync_mode batch_size"
#     exit 1
fi


export OMP_NUM_THREADS=4
export DLCOMM_RAND="TRUE"
export DLCOMM_HALF="TRUE"
mkdir -p ./stats
mkdir -p ./perf_log
syncmode=21 # sync

for((i=0;i<20;i=i+1))
do
    (mpirun -mca btl_tcp_if_include ens3f1 --prefix $MPI_HOME -x DLCOMM_HALF -x DLCOMM_RAND -x NCCL_IB_DISABLE=1 -x OMP_NUM_THREADS -x NCCL_IB_DISABLE=1 -x PATH -x LD_LIBRARY_PATH --host d7,d8 -n 16 --oversubscribe  python trainiter_flatten.py --itr $i --part 0 --partN 1 --lr 1.0 --log DEBUG --anneal 10  --batch 128 --syncmode $syncmode  > epoch$i.stdout) &> epoch$i.stderr
done

