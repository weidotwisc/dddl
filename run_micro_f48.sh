export OMP_NUM_THREADS=4
export DLCOMM_CHUNK=4
mpirun -mca btl_tcp_if_include ens3f1 --prefix $MPI_HOME -x NCCL_IB_DISABLE=1 -x OMP_NUM_THREADS -x DLCOMM_CHUNK -x NCCL_IB_DISABLE=1 -x NCCL_SOCKET_IFNAME=ens3f1  -x PATH -x LD_LIBRARY_PATH --host d4,d5 -n 16 --oversubscribe microdriver 2 100 100
