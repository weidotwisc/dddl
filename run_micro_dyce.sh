export OMP_NUM_THREADS=4
export NETWORK_INTFACE=ens1f0
export DLCOMM_CHUNK=1
mpirun -mca btl_tcp_if_include ${NETWORK_INTFACE}  --prefix $MPI_HOME -x NCCL_IB_DISABLE=1 -x OMP_NUM_THREADS -x DLCOMM_CHUNK -x NCCL_IB_DISABLE=1 -x NCCL_SOCKET_IFNAME=${NETWORK_INTFACE}  -x PATH -x LD_LIBRARY_PATH --host d5,d4 -n 8 --oversubscribe microdriver 11 10 100
