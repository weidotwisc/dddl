all:	
	mpic++ -fPIC ${CFLAGS}  -Wall -I ${CUDA_HOME}/include  -I ${NCCL_HOME}/include -o test_nccl test_nccl.cpp -L ${NCCL_HOME}/lib -lnccl -L ${CUDA_HOME}/lib64 -lcuda -lcudart -lcublas
