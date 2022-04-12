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
4. PyTorch (We recommend using virtualenv to install PyTorch):
  - A typical PyTorch installation looks like this, 
  ```
  pip install torch==1.7.1+cu110 torchvision==0.8.2+cu110 torchaudio==0.7.2 -f https://download.pytorch.org/whl/torch_stable.html 
  ```


# DDDL library installation:
1. Build libcomm.so.
- Export 3 environment variables: CUDA_HOME, MPI_HOME, NCCL_HOME. Then, in the checkedout dddl repo, do the following (dlcomm.profile will pickup enviroment variables and setup proper  env variable (e.g., DLCOMM_HOME) for building and running)
```
source dlcomm.profile 
make
```
2. Install PyBLC plug in your python virtual env.
```
cd PyBLC
make 
python setup_loader.py install
```

# Run CIFAR-10 Demo (ADPSGD)
1. Prepare CIFAR-10 experiment in your working directory (e.g., /tmp/cifar10), 
```
mkdir -p /tmp/cifar10
cd /tmp/cifar10
${DLCOMM_HOME}/pytorch/pytorch-cifar/prep.sh
./run_f48.sh resnet adpsgd 128 0.1 320 1
```
Note, most likely, you need to change the hostname (e.g. d2 and d3), port number (e.g., ens3f1) in run_f48.sh to work on your cluster.

2. TODO (demo a straggler case against sync mode)



