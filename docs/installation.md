# Installation

## Dependencies:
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


## DDDL library installation:
1. Build libcomm.so.
- Export 3 environment variables: CUDA_HOME, MPI_HOME, NCCL_HOME. Then, in the checkedout dddl repo, do the following 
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



