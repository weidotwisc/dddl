# dddl
decentralized distributed deep learning 

## micro-benmark
### src
* utils 
  * Timer.cpp (Timer) Four timers are of special interests: D2H, COMM, SUM, H2D.
  * CommUtils.cpp (Implements different *communication pattern*, e.g., FIXED, ALTERNATING, RANDOME, WORST)
* cuda 
  * CudaUtils.cu (allocate, memcpy and etc)
* micro
  * MicroBen.cpp (the abstract class all other benchmarks inherit from)
  * NCCL.cpp (nccl benchmark)
  * P2PHalf.cpp (the communicatoin pattern used in ADPSGD)
  * P2PWhole.cpp (the communication pattern used in DPSGD, TODO)
  * MicroDriver.cpp (**main function**)
### build
1. *source dlcomm.profile* (in repo)
2. *source speech.profile* (specific to each user, the following example is on dyce cluster)
```
export MPI_C_COMPILER=${MPI_HOME}/bin/mpicc
export MPI_CXX_COMPILER=${MPI_HOME}/bin/mpicxx
export DLCOMM_PLATFORM=dyce
export OMP_NUM_THREADS=4
export CUDA_HOME=/usr/local/cuda
export NCCL_HOME=/mnt/nfs/nfsshare/INSTALLS/nccl_2.3.5-2+cuda9.2_x86_64
export MPI_HOME=/mnt/nfs/nfsshare/INSTALLS/OpenMPI3.1.1_cu9.2
export PATH="~/bin:${CUDA_HOME}/bin:${MPI_HOME}/bin":$PATH
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${MPI_HOME}/lib:${NCCL_HOME}/lib/:"$LD_LIBRARY_PATH
```
3. *make microdriver*
### run (dyce)
*mpirun -x NCCL_IB_DISABLE=1 -np 16 --oversubscribe --host d5,d6,d7,d8 microdriver bench_id iter_num payload (MB)*

* bench_id
  * 0: NCCL
  * 1: HALF/FIXED (Each pair of learners are always on the same server and the neighbor relationship is fixed)
  * 2: HALF/ALTERNATING (Each learner talks to its left/right and right/left neighbor in different iterations)
  * 3: HALF/RANDOM (Each learner picks a random learner to talk)
  * 4: HALF/WORST (Each learner always picks a learner on a remote server)
### output
  e.g.: bench_4_iters_100_mb_165_4x4.log (4 is bench id, 100 is iter number, 165 is payload size, 4x4 means 4 GPUs per server, , 4 servers in total). 
  
  The output is divided to equal-size chunks, which represents a Timer each. Each chunk is a 2D matrix, the rows of the matrix is indexed by learner id (i.e. the number of rows is equal to number of learners), the columns of the matrix is indexed by iter id (i.e., the number of columns is equal to the number of iterations).
