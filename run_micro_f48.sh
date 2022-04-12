export OMP_NUM_THREADS=4
mpirun -mca btl_tcp_if_include ens3f1 --prefix $MPI_HOME -x NCCL_IB_DISABLE=1 -x OMP_NUM_THREADS -x NCCL_IB_DISABLE=1 -x NCCL_SOCKET_IFNAME=ens3f1  -x PATH -x LD_LIBRARY_PATH --host d2,d3,d4,d5 -n 32 --oversubscribe microdriver 0 10 500
