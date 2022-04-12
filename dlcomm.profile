if [[ -z "${CUDA_HOME}"  ||  -z "${MPI_HOME}" || -z "{NCCL_HOME}" ]];
then
    echo "ENV CUDA_HOME MPI_HOME NCCL_HOME must be set! E.g.,"
    echo "export CUDA_HOME=/usr/local/cuda-11.0"
    echo "export MPI_HOME=/mnt/nfs/d3nvme0/userhomes/weiz/installs/openmpi-3.1.6"
    echo "export NCCL_HOME=/mnt/nfs/d3nvme0/userhomes/weiz/src/nccl/build"
    return -1
fi

DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
export DLCOMM_HOME=$DIR

export MPICXX=${MPI_HOME}/bin/mpicxx
export MPI_INCL_DIR=${MPI_HOME}/include
export MPI_LIB_DIR=${MPI_HOME}/lib
export CXX=g++
export PATH=$PATH:${CUDA_HOME}/bin:${MPI_HOME}/bin
export LD_LIBRARY_PATH=${DLCOMM_HOME}/lib:${DLCOMM_HOME}/PyBlc:${MPI_HOME}/lib:${NCCL_HOME}/lib:$LD_LIBRARY_PATH
