# Overview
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
  
### visulization output
 *python microbench.py bench_4_iters_100_mb_165_4x4.log start_iter(e.g., 40) end_iter (e.g., 60)*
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
![comm.pdf](./demos/micro/comm.pdf)
