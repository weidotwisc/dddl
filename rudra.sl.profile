DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
export DLCOMM_HOME=$DIR
export MPI_HOME=/usr/local/openmpi-cuda/
export MPICXX=${MPI_HOME}/bin/mpic++
export CUDA_HOME=/usr/local/cuda-8.0/
export NVCC=${CUDA_HOME}/bin/nvcc
export CXX=g++
export LD_LIBRARY_PATH=${DLCOMM_HOME}/lib:$LD_LIBRARY_PATH