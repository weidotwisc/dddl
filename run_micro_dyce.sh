export OMP_NUM_THREADS=4
export NETWORK_INTFACE=ens1f0
mpirun -mca btl_tcp_if_include ${NETWORK_INTFACE}  --prefix $MPI_HOME -x NCCL_IB_DISABLE=1 -x OMP_NUM_THREADS -x NCCL_IB_DISABLE=1 -x NCCL_SOCKET_IFNAME=${NETWORK_INTFACE}  -x PATH -x LD_LIBRARY_PATH --host d5,d4 -n 8 --oversubscribe microdriver 0 10 100
