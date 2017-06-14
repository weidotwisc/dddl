DLCOMM_SRC := ./src/dlcommC.cpp 
DLCOMM_OBJS := $(DLCOMM_SRC:%.cpp=%.o)

TEST_SRC := ./test/test.cpp
TEST_OBJS := $(TEST_SRC:%.cpp=%.o)

LIBDIR := lib

DLCOMMLIB := $(LIBDIR)/libdlcomm.so

./src/%.o: ./src/%.cpp
	$(MPICXX)  -fpic -shared -c $< -o $@

./test/%.o: ./test/%.cpp	
	$(CXX) -O3 -c -I${DLCOMM_HOME}/include $< -o $@
all:libdlcomm

$(DLCOMMLIB):	$(DLCOMM_OBJS)  $(LIBDIR)
	$(MPICXX) -fpic -shared $(DLCOMM_OBJS) -L${MPI_HOME}/lib -o $@ 


$(LIBDIR): $(DLCOMM_OBJS) 
	mkdir -p $(LIBDIR)	
	mkdir -p include
	cp ./src/*.h ./include
	
	
.PHONY: libdlcomm
libdlcomm: $(DLCOMMLIB)

dlcommtest: $(DLCOMMLIB) $(TEST_OBJS)
	$(CXX)  $(TEST_OBJS) -o "$@" -L${DLCOMM_HOME}/lib -ldlcomm

clean:
	$(RM) -fr dlcommtest ./lib ./include *.o ./src/*.o ./test/*.o
