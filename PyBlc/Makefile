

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
ifeq ($(DLCOMM_PLATFORM), f48)
	ifdef OPENCV_HOME
	CFLAGS=-O3 -I${OPENCV_HOME}/include/opencv4 -L${OPENCV_HOME}/lib64 -DDF48 -std=c++11 -lopencv_imgcodecs
	endif
endif
all:
	g++ -fPIC ${CFLAGS}  -c customdataloader.cpp
	g++ -fPIC ${CFLAGS}  -c blc_loader_interf.cpp
	mpic++ -fPIC ${CFLAGS}  -I ${CUDA_HOME}/include -I ${DLCOMM_HOME}/include -I ${NCCL_HOME}/include -c blc_sync_interf.cpp

	g++ -o blcldr_cppinterf_t -fPIC ${CFLAGS}  blcldr_cppinterf_t.C -L . customdataloader.o -lpthread  -L${OPENCV_HOME}/lib64 -lopencv_core -lopencv_highgui -lopencv_imgproc
	g++ -o cvlt -fPIC ${CFLAGS}  cvlt.C -L . customdataloader.o -lopencv_core -lopencv_highgui -lopencv_imgproc

	mpic++ -shared -o libpyblc.so customdataloader.o blc_loader_interf.o blc_sync_interf.o -lpthread -lopencv_core -lopencv_highgui -lopencv_imgproc -L ${BLC_PY_OPENMPI}/lib  ${MPI_FLAGS} -L ${CUDA_HOME}/lib64 -lcuda -lcudart -lcublas -L ${DLCOMM_HOME}/lib -ldlcomm -L ${NCCL_HOME}/lib -lnccl -fopenmp ${CFLAGS}

	gcc -o blcldr_cinterf_t -fPIC ${CFLAGS}  blcldr_cinterf_t.c -L . -lpyblc
	gcc -o blcldr_cintwithb_t -fPIC ${CFLAGS}  blcldr_cintwithb_t.c -L . -lpyblc
	gcc -o blcsnc_cinterf_t -fPIC ${CFLAGS}  blcsnc_cinterf_t.c -L . -lpyblc

	mpic++  -fPIC ${CFLAGS} -I ${CUDA_HOME}/include -o Test_GatherDistrib Test_GatherDistrib.C -L ${CUDA_HOME}/lib64 -lcuda -lcudart -lcublas
	mpic++  -fPIC ${CFLAGS} -I ${CUDA_HOME}/include -o Test_GatherDistrib2 Test_GatherDistrib2.C -L ${CUDA_HOME}/lib64 -lcuda -lcudart -L . -lpyblc
	mpic++  -fPIC ${CFLAGS} -I ${CUDA_HOME}/include -o Test_GatherDistrib3 Test_GatherDistrib3.C -L ${CUDA_HOME}/lib64 -lcuda -lcudart -L . -lpyblc
clean:
	rm -f *.o libpyblc.so blcldr_cppinterf_t cvlt blcldr_cinterf_t Test_GatherDistrib Test_GatherDistrib2 Test_GatherDistrib3 blcldr_cintwithb_t blcsnc_cinterf_t
	rm -rf build

blc_sync_interf.o: blc_sync_interf.cpp blc_sync_interf.h

