

CUDA_HOME?=/usr/local/cuda-9.1
#BLC_PY_OPENMPI?=/usr/local/OpenMPI3.0.0_cuda9.1/
BLC_PY_OPENMPI?=${MPI_HOME}
DLCOMM_HOME?=/mnt/glusterfs/GVolStrp1/userhomes/weiz/dddl
CFLAGS=-O3
ifeq ($(DLCOMM_PLATFORM), wsc)
	MPI_FLAGS=""
else
	MPI_FLAGS="-lmpi"
endif


all:
	mpic++ -fPIC ${CFLAGS}  -I ${CUDA_HOME}/include -I ${DLCOMM_HOME}/include -I ${NCCL_HOME}/include -c blc_sync_interf.cpp

	mpic++ -shared -o libpyblc.so blc_sync_interf.o -lpthread  -L ${BLC_PY_OPENMPI}/lib  ${MPI_FLAGS} -L ${CUDA_HOME}/lib64 -lcuda -lcudart -lcublas -L ${DLCOMM_HOME}/lib -ldlcomm -L ${NCCL_HOME}/lib -lnccl -fopenmp ${CFLAGS}

	
clean:
	rm -f *.o libpyblc.so blcldr_cppinterf_t cvlt blcldr_cinterf_t Test_GatherDistrib Test_GatherDistrib2 Test_GatherDistrib3 blcldr_cintwithb_t blcsnc_cinterf_t
	rm -rf build

blc_sync_interf.o: blc_sync_interf.cpp blc_sync_interf.h


