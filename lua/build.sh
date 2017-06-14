cmake -E make_directory build && cd build && cmake .. && make
mkdir -p $DLCOMM_HOME/lua/dlcomm
cp $DLCOMM_HOME/lua/init.lua $DLCOMM_HOME/lua/dlcomm
cp $DLCOMM_HOME/lua/build/libldlcomm.so $DLCOMM_HOME/lua/dlcomm
