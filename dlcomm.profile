DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )
export DLCOMM_HOME=$DIR
if  [ x$DLCOMM_PLATFORM == "xMAC" ]
then
     echo "MAC"
     export MPI_HOME=/Users/weiz/install
     export MPICXX=${MPI_HOME}/bin/mpicxx
     export MPI_INCL_DIR=${MPI_HOME}/include
     export MPI_LIB_DIR=${MPI_HOME}/lib
     export CUDA_HOME=/Developer/NVIDIA/CUDA-8.0
     ##export CXX=/usr/local/CellDLCOMM/gcc/7.1.0/bin/g++-7 ## for -fopenmp
     export CXX=g++
elif [ x$DLCOMM_PLATFORM == "xdyce" ]
then
     echo "DYCE"
     export MPI_HOME=/mnt/nfs/nfsshare/INSTALLS/OpenMPI3.1.1_cu9.2
     export MPICXX=${MPI_HOME}/bin/mpicxx
     export MPI_INCL_DIR=${MPI_HOME}/include
     export MPI_LIB_DIR=${MPI_HOME}/lib
     export CUDA_HOME=/usr/local/cuda
     export CXX=g++
     export BLC_PY_OPENMPI=${MPI_HOME}
     export NCCL_HOME=/mnt/nfs/nfsshare/INSTALLS/nccl_2.3.5-2+cuda9.2_x86_64/
elif [ x$DLCOMM_PLATFORM == "xdigits" ]
then
     echo "digits"
     export MPI_HOME=/raid/weiz/install
     export MPICXX=${MPI_HOME}/bin/mpicxx
     export MPI_INCL_DIR=${MPI_HOME}/include
     export MPI_LIB_DIR=${MPI_HOME}/lib
     export CUDA_HOME=/usr/local/cuda
     export CXX=g++
elif [ x$DLCOMM_PLATFORM == "xcs" ]
then
     echo "Composable System"
     export MPI_HOME=/home/weiz/gpfs/install
     export MPICXX=${MPI_HOME}/bin/mpicxx
     export MPI_INCL_DIR=${MPI_HOME}/include
     export MPI_LIB_DIR=${MPI_HOME}/lib
     export CUDA_HOME=/usr/local/cuda
     export CXX=g++
elif [ x$DLCOMM_PLATFORM == "xres92" ]
then
     echo "res92"
     #export MPI_HOME=/home/weiwisc/install/
     export MPICXX=${MPI_HOME}/bin/mpicxx
     export MPI_INCL_DIR=${MPI_HOME}/include
     export MPI_LIB_DIR=${MPI_HOME}/lib
     #export CUDA_HOME=/gpfs/automountdir/r92gpfs01/weiwisc/cuda-8.0
     export CXX=g++
elif [ x$DLCOMM_PLATFORM == "xccc" ]
then
     echo "CCC"
     export MPI_HOME=/u/bmbelgod/openmpi-2.0.2/x86_64/
     export MPICXX=${MPI_HOME}/bin/mpicxx
     export MPI_INCL_DIR=${MPI_HOME}/include
     export MPI_LIB_DIR=${MPI_HOME}/lib
     export CUDA_HOME=/usr/local/cuda
     export NVCC=${CUDA_HOME}/bin/nvcc
     export CXX=g++
     source /u/hzhang1/torch/install/bin/torch-activate
elif [ x$DLCOMM_PLATFORM == "xf48" ]
then
     echo "f48 machines"
     #export MPI_HOME=/mnt/glusterfs/GVolStrp1/MPI/OMPI311_cu92
     #export NCCL_HOME=/mnt/glusterfs/GVolStrp1/userhomes/weiz/nccl/build
     #export NCCL_HOME=/mnt/glusterfs/GVolStrp1/MPI/nccl_2.3.5-2+cuda9.2_x86_64
     export MPICXX=${MPI_HOME}/bin/mpicxx
     export MPI_INCL_DIR=${MPI_HOME}/include
     export MPI_LIB_DIR=${MPI_HOME}/lib
     #export CUDA_HOME=/usr/local/cuda-9.2/
     export NVCC=${CUDA_HOME}/bin/nvcc
     export CXX=g++
     
else
     echo "Default"
     #export MPI_HOME=/usr
     export MPICXX=${MPI_HOME}/bin/mpicxx
     export MPI_INCL_DIR=${MPI_HOME}/include
     export MPI_LIB_DIR=${MPI_HOME}/lib
     #export CUDA_HOME=/opt/cuda
     export CXX=g++
fi
export BLC_PY_OPENMPI=${MPI_HOME}
export LD_LIBRARY_PATH=${DLCOMM_HOME}/lib:${DLCOMM_HOME}/PyBlc:${MPI_HOME}/lib:${NCCL_HOME}/lib:$LD_LIBRARY_PATH

if [ x$DLCOMM_PLATFORM == "xf48" ]
then
   export LD_LIBRARY_PATH=${OPENCV_HOME}/lib64:$LD_LIBRARY_PATH
fi
export LUA_CPATH="$DLCOMM_HOME/lib/?.so;$DLCOMM_HOME/lua/dlcomm/?.so;"$LUA_CPATH
export LUA_PATH="$DLCOMM_HOME/lua/?/init.lua;"$LUA_PATH