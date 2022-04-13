# Dependencies:
1. CUDA (we assume that CUDA compiler has been installed somewhere in the system):
  * E.g.,
  ```
  CUDA_HOME=/usr/local/cuda-11.0
  ```
2. MPI (we recommend OpenMPI https://www.open-mpi.org):
  - A typical configuration looks like this:
  ```
  ./configure --prefix=/mnt/nfs/d3nvme0/userhomes/weiz/installs/openmpi-3.1.6 --enable-mpi-cxx --enable-shared  --with-slurm --enable-event-thread-\
support --enable-opal-multi-threads --enable-orte-progress-threads --enable-mpi-thread-multiple --enable-mpi-ext=affinity,cuda --with-cu\
da=/usr/local/cuda-11.0/
```
```
  MPI_HOME=/mnt/nfs/d3nvme0/userhomes/weiz/installs/openmpi-3.1.6
```
3. NCCL (we recommend building from source https://github.com/NVIDIA/nccl)
  - A typical build is just via make from nccl source directory
  ```
  NCCL_HOME=/mnt/nfs/d3nvme0/userhomes/weiz/src/nccl/build
  ```
# Build microdriver:
1. compile
- Export 3 environment variables: CUDA_HOME, MPI_HOME, NCCL_HOME. Then, in the checkedout dddl repo, do the following (dlcomm.profile will pickup enviroment variables and setup proper  env variable (e.g., DLCOMM_HOME) for building and running)
```
source dlcomm.profile 
make microdriver
```

# Run (f48)
```
export OMP_NUM_THREADS=4
mpirun -mca btl_tcp_if_include ens3f1 --prefix $MPI_HOME -x NCCL_IB_DISABLE=1 -x OMP_NUM_THREADS -x NCCL_IB_DISABLE=1 -x NCCL_SOCKET_IFNAME=ens3f1  -x PATH -x LD_LIBRARY_PATH --host d1,d4 -n 16 --oversubscribe microdriver bench_id iter_num payload (MB)*
```

* bench_id
  * 0: NCCL
  * 1: HALF/FIXED (Each pair of learners are always on the same server and the neighbor relationship is fixed)
  * 2: HALF/ALTERNATING (Each learner talks to its left/right and right/left neighbor in different iterations)
  * 3: HALF/RANDOM (Each learner picks a random learner to talk)
  * 4: HALF/WORST (Each learner always picks a learner on a remote server)
  * 11: HALF/FIXED (Each learner picks a fixed neighbor and the total message is chuncked to 64 pieces, towards optimization).
  
## output
  e.g.: bench_4_iters_100_mb_165_4x4.log (4 is bench id, 100 is iter number, 165 is payload size in MB, 4x4 means 4 GPUs per server, , 4 servers in total). 
  
  The output is divided to equal-size chunks, which represents a Timer each. Each chunk is a 2D matrix, the rows of the matrix is indexed by learner id (i.e. the number of rows is equal to number of learners), the columns of the matrix is indexed by iter id (i.e., the number of columns is equal to the number of iterations).
  
## visulization output
 *python scripts/profiling/microbench.py bench_4_iters_100_mb_165_4x4.log start_iter(e.g., 40) end_iter (e.g., 60)*
 ```
 ['d2h', 'comm', 'sum', 'h2d']
---- mean across iterations ----
[[0.01260524 0.12963048 0.02304476 0.01502905]
 [0.0131881  0.14524857 0.0264881  0.01644857]
 [0.01415333 0.1225019  0.03064048 0.01525238]
 [0.0139819  0.12682905 0.0332981  0.01617238]
 [0.01257429 0.12949095 0.02352762 0.01501286]
 [0.01275    0.15162381 0.02180476 0.01552381]
 [0.01394381 0.1282619  0.02418476 0.01716952]
 [0.01388333 0.13692429 0.02239905 0.0171181 ]
 [0.01315667 0.16723381 0.02380571 0.01582714]
 [0.01313952 0.1482681  0.02535571 0.01667762]
 [0.01504381 0.15498    0.03156    0.01672571]
 [0.01573667 0.17448667 0.02888667 0.01892857]
 [0.01319333 0.15048524 0.04064762 0.01553333]
 [0.01516429 0.15181571 0.02086143 0.01503429]
 [0.01649095 0.14634762 0.03490238 0.02026048]
 [0.01762333 0.16546524 0.03165    0.02328286]]
----mean across learners ----
[0.01416429 0.14559958 0.02769107 0.01687479]
---- summation ----
0.204329732143
```
[[comm.pdf]](../demos/micro/comm.pdf)

# Source Code Briefing
## src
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

