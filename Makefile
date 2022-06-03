DLCOMM_SRC := ./src/dlcommC.cpp 
DLCOMM_OBJS := $(DLCOMM_SRC:%.cpp=%.o)

DLCOMM_SYNCP2P_SRC := ./src/syncp2p/SyncP2P.cpp
DLCOMM_SYNCP2P_OBJS := $(DLCOMM_SYNCP2P_SRC:%.cpp=%.o)

DLCOMM_SYNCP2PADV_SRC := ./src/syncp2padv/SyncP2PAdv.cpp
DLCOMM_SYNCP2PADV_OBJS := $(DLCOMM_SYNCP2PADV_SRC:%.cpp=%.o)

DLCOMM_SYNCP2PADVHALF_SRC := ./src/syncp2padvhalf/SyncP2PAdvHalf.cpp
DLCOMM_SYNCP2PADVHALF_OBJS := $(DLCOMM_SYNCP2PADVHALF_SRC:%.cpp=%.o)


DLCOMM_SYNCP2PADVRAND_SRC := ./src/syncp2padvrand/SyncP2PAdvRand.cpp
DLCOMM_SYNCP2PADVRAND_OBJS := $(DLCOMM_SYNCP2PADVRAND_SRC:%.cpp=%.o)

DLCOMM_SYNCP2PADVHALFRAND_SRC := ./src/syncp2padvhalfrand/SyncP2PAdvHalfRand.cpp
DLCOMM_SYNCP2PADVHALFRAND_OBJS := $(DLCOMM_SYNCP2PADVHALFRAND_SRC:%.cpp=%.o)

DLCOMM_ASYNCP2P_SRC := ./src/asyncp2p/AsyncP2P.cpp
DLCOMM_ASYNCP2P_OBJS := $(DLCOMM_ASYNCP2P_SRC:%.cpp=%.o)

DLCOMM_ASYNCP2PATOM_SRC := ./src/asyncp2patom/AsyncP2PAtom.cpp
DLCOMM_ASYNCP2PATOM_OBJS := $(DLCOMM_ASYNCP2PATOM_SRC:%.cpp=%.o)

DLCOMM_ASYNCP2PATOMRAND_SRC := ./src/asyncp2patomrand/AsyncP2PAtomRand.cpp
DLCOMM_ASYNCP2PATOMRAND_OBJS := $(DLCOMM_ASYNCP2PATOMRAND_SRC:%.cpp=%.o)

DLCOMM_ASYNCP2PATOMSUPER_SRC := ./src/asyncp2patomsuper/AsyncP2PAtomSuper.cpp
DLCOMM_ASYNCP2PATOMSUPER_OBJS := $(DLCOMM_ASYNCP2PATOMSUPER_SRC:%.cpp=%.o)

DLCOMM_ASYNCP2PATOMSUPERRAND_SRC := ./src/asyncp2patomsuperrand/AsyncP2PAtomSuperRand.cpp
DLCOMM_ASYNCP2PATOMSUPERRAND_OBJS := $(DLCOMM_ASYNCP2PATOMSUPERRAND_SRC:%.cpp=%.o)

DLCOMM_ASYNCP2PADV_SRC := ./src/asyncp2padv/AsyncP2PAdv.cpp
DLCOMM_ASYNCP2PADV_OBJS := $(DLCOMM_ASYNCP2PADV_SRC:%.cpp=%.o)

DLCOMM_CHORD_SRC := ./src/chord/Chord.cpp
DLCOMM_CHORD_OBJS := $(DLCOMM_CHORD_SRC:%.cpp=%.o)

DLCOMM_COMPRESSION_SRC := ./src/compression/CC.cpp
DLCOMM_COMPRESSION_OBJS := $(DLCOMM_COMPRESSION_SRC:%.cpp=%.o)

UTILS_SRC :=  ./src/utils/MathUtils.cpp ./src/utils/OPTIM.cpp ./src/utils/Timer.cpp ./src/utils/CommUtils.cpp
UTILS_OBJS := $(UTILS_SRC:%.cpp=%.o)

CUDA_SRC := ./src/cuda/CudaUtils.cu
CUDA_OBJS := $(CUDA_SRC:%.cu=%.o)

TEST_SRC := ./test/test.cpp
TEST_OBJS := $(TEST_SRC:%.cpp=%.o)

TEST_ASYNC_ATOM_SRC := ./test/TestAsyncAtom.cpp
TEST_ASYNC_ATOM_OBJS := $(TEST_ASYNC_ATOM_SRC:%.cpp=%.o)

MicroBench_SRC := ./src/micro/MicroDriver.cpp ./src/micro/MicroBench.cpp ./src/micro/P2PHalf.cpp ./src/micro/NCCL.cpp ./src/micro/NCCL_DPSGD.cpp ./src/micro/P2PChunk.cpp
MicroBench_OBJS := $(MicroBench_SRC:%.cpp=%.o)

NVCC ?= nvcc

DLCOMM_CXXFLAGS := $(CXXFLAGS) -std=c++11 -O3 -I$(CUDA_HOME)/include/ -I ${NCCL_HOME}/include -I$(DLCOMM_HOME)/src   -fpic -shared  -ftree-vectorize -ffast-math # -march=native -mtune=native
DLCOMM_LDFLAGS := $(LDFLAGS) -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib  -L ${NCCL_HOME}/lib -lpthread -lcudart -lcublas -lnccl 

ifeq ($(DLCOMM_PLATFORM), MAC)
	# MAC
	DLCOMM_CXXFLAGS := $(DLCOMM_CXXFLAGS) -D__APPLE__
else 
	DLCOMM_CXXFLAGS := $(DLCOMM_CXXFLAGS) -fopenmp
	DLCOMM_LDFLAGS := $(DLCOMM_LDFLAGS) -fopenmp 
	
	ifeq ($(DLCOMM_PLATFORM), res92)
		DLCOMM_CXXFLAGS := $(DLCOMM_CXXFLAGS) -DPPC64LE
		DLCOMM_LDFLAGS := $(DLCOMM_LDFLAGS)  -DPPC64LE
	endif
	ifeq ($(DLCOMM_PLATFORM), p9)
		DLCOMM_CXXFLAGS := $(DLCOMM_CXXFLAGS) -DPPC64LE
		DLCOMM_LDFLAGS := $(DLCOMM_LDFLAGS)  -DPPC64LE
	endif
	ifeq ($(DLCOMM_PLATFORM), wsc)
		DLCOMM_CXXFLAGS := $(DLCOMM_CXXFLAGS) -DPPC64LE
		DLCOMM_LDFLAGS := $(DLCOMM_LDFLAGS)  -DPPC64LE
	endif
	ifeq ($(DLCOMM_PLATFORM), aimos)
		DLCOMM_CXXFLAGS := $(DLCOMM_CXXFLAGS) -DPPC64LE
		DLCOMM_LDFLAGS := $(DLCOMM_LDFLAGS)  -DPPC64LE
		NVCCFLAGS := -std=c++11 -Xcompiler -D__CORRECT_ISO_CPP11_MATH_H_PROTO
	endif
endif

LIBDIR := lib

DLCOMMLIB := $(LIBDIR)/libdlcomm.so

./src/%.o: ./src/%.cpp
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@
	
./src/syncp2p/%.o: ./src/syncp2p/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@

./src/syncp2padv/%.o: ./src/syncp2padv/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@
	
./src/syncp2padvhalf/%.o: ./src/syncp2padvhalf/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@

./src/syncp2padvrand/%.o: ./src/syncp2padvrand/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@

./src/syncp2padvhalfrand/%.o: ./src/syncp2padvhalfrand/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@

./src/asyncp2p/%.o: ./src/asyncp2p/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@
	
./src/asyncp2patom/%.o: ./src/asyncp2patom/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@
	
./src/asyncp2patomrand/%.o: ./src/asyncp2patomrand/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@
	
./src/asyncp2patomsuper/%.o: ./src/asyncp2patomsuper/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@
	
./src/asyncp2patomsuperrand/%.o: ./src/asyncp2patomsuperrand/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@

./src/asyncp2padv/%.o: ./src/asyncp2padv/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@

./src/chord/%.o: ./src/chord/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@
	
./src/compression/%.o: ./src/compression/%.cpp
	echo $(DLCOMM_CXXFLAGS)
	$(MPICXX)  -fpic -shared -c $(DLCOMM_CXXFLAGS) $< -o $@

./src/utils/%.o: ./src/utils/%.cpp
	$(MPICXX) -fpic -shared $(DLCOMM_CXXFLAGS) -c $< -o $@
	
./src/cuda/%.o:	./src/cuda/%.cu
	$(NVCC) -m64 -c -Xcompiler -fPIC $(NVCCFLAGS)   $< -o $@

./test/%.o: ./test/%.cpp	
	$(CXX) -O3 -c -I$(CUDA_HOME)/include/ -I${DLCOMM_HOME} -I${DLCOMM_HOME}/include $< -o $@
	
./src/micro/%.o: ./src/micro/%.cpp
	$(MPICXX) -fpic -shared $(DLCOMM_CXXFLAGS) -c $< -o $@
	

all:libdlcomm

$(DLCOMMLIB):	$(DLCOMM_OBJS)  $(DLCOMM_SYNCP2P_OBJS) $(DLCOMM_SYNCP2PADV_OBJS) $(DLCOMM_SYNCP2PADVHALF_OBJS) $(DLCOMM_SYNCP2PADVRAND_OBJS) $(DLCOMM_SYNCP2PADVHALFRAND_OBJS) $(DLCOMM_ASYNCP2P_OBJS) $(DLCOMM_ASYNCP2PADV_OBJS) $(DLCOMM_CHORD_OBJS)  $(DLCOMM_ASYNCP2PATOM_OBJS) $(DLCOMM_ASYNCP2PATOMRAND_OBJS) $(DLCOMM_ASYNCP2PATOMSUPER_OBJS) $(DLCOMM_ASYNCP2PATOMSUPERRAND_OBJS) $(DLCOMM_COMPRESSION_OBJS) $(CUDA_OBJS) $(UTILS_OBJS)	$(LIBDIR) 
	$(MPICXX) -fpic -shared $(DLCOMM_OBJS) $(DLCOMM_SYNCP2P_OBJS) $(DLCOMM_SYNCP2PADV_OBJS) $(DLCOMM_SYNCP2PADVHALF_OBJS) $(DLCOMM_SYNCP2PADVRAND_OBJS) $(DLCOMM_SYNCP2PADVHALFRAND_OBJS) $(DLCOMM_ASYNCP2P_OBJS)  $(DLCOMM_ASYNCP2PADV_OBJS) $(DLCOMM_CHORD_OBJS) $(DLCOMM_ASYNCP2PATOM_OBJS) $(DLCOMM_ASYNCP2PATOMRAND_OBJS) $(DLCOMM_ASYNCP2PATOMSUPER_OBJS) $(DLCOMM_ASYNCP2PATOMSUPERRAND_OBJS) $(DLCOMM_COMPRESSION_OBJS) $(CUDA_OBJS) $(UTILS_OBJS)	 -L${MPI_HOME}/lib -L${MPI_HOME}/lib64 -o $@ $(DLCOMM_LDFLAGS) 


$(LIBDIR): $(DLCOMM_OBJS) 
	mkdir -p $(LIBDIR)	
	mkdir -p include
	cp ./src/*.h ./include
	
	
.PHONY: libdlcomm
libdlcomm: $(DLCOMMLIB)

dlcommtest: $(DLCOMMLIB) $(TEST_OBJS)
	$(CXX)  $(TEST_OBJS) -o "$@" -L${DLCOMM_HOME}/lib -ldlcomm

testasync: $(DLCOMMLIB) $(TEST_ASYNC_ATOM_OBJS)
	$(CXX)  $(TEST_ASYNC_ATOM_OBJS) -o "$@" -L${DLCOMM_HOME}/lib -ldlcomm

microdriver: $(CUDA_OBJS) $(UTILS_OBJS) $(MicroBench_OBJS)
	$(MPICXX) $(CUDA_OBJS) $(UTILS_OBJS) $(MicroBench_OBJS) -o "$@" $(DLCOMM_LDFLAGS)
	
clean:
	$(RM) -fr microdriver dlcommtest ./lib ./include *.o ./src/*.o ./src/syncp2p/*.o ./src/syncp2padv/*.o ./src/synp2padvhalf/*.o ./src/syncp2padvrand/*.o ./src/syncp2padvhalfrand/*.o ./src/asyncp2p/*.o ./src/asyncp2padv/*.o ./src/chord/*.o ./src/asyncp2patom/*.o  ./src/asyncp2patomrand/*.o ./src/asyncp2patomsuper/*.o ./src/asyncp2patomsuperrand/*.o ./src/compression/*.o ./test/*.o ./cuda/*.o ./src/utils/*.o ./src/micro/*.o 
