#!/bin/bash

###################################################################
# misc variables
###################################################################
THIS_FILE_NAME=${0##*/}
THIS_FILE_PATH=`dirname $0`
DATE_STAMP=$(date +%Y%m%d_%H%M%S)

usage() {
    echo "USAGE:" >&2
    echo " $THIS_FILE_NAME <node1:c699XXX> <node2:c699XXX> " >&2
    echo "" >&2
}

if [ "$#" != "2" ]; then
    echo "illegal parameters:"
    usage
    exit 1
fi

node1=$1
node2=$2

export OMP_NUM_THREADS=4

source /gpfs/wscgpfs01/kayi/codes/source_pytorch.sh
source ${THIS_FILE_PATH}/dlcomm.profile

# 1x2
mpirun -x PATH -x LD_LIBRARY_PATH --np 2 --host ${node1},${node2} --oversubscribe microdriver 0 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 2 --host ${node1},${node2} --oversubscribe microdriver 1 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 2 --host ${node1},${node2} --oversubscribe microdriver 2 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 2 --host ${node1},${node2} --oversubscribe microdriver 3 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 2 --host ${node1},${node2} --oversubscribe microdriver 4 100 165
# 3x2
mpirun -x PATH -x LD_LIBRARY_PATH --np 6 --host ${node1},${node2} --oversubscribe microdriver 0 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 6 --host ${node1},${node2} --oversubscribe microdriver 1 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 6 --host ${node1},${node2} --oversubscribe microdriver 2 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 6 --host ${node1},${node2} --oversubscribe microdriver 3 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 6 --host ${node1},${node2} --oversubscribe microdriver 4 100 165
# 6x2
mpirun -x PATH -x LD_LIBRARY_PATH --np 12 --host ${node1},${node2} --oversubscribe microdriver 0 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 12 --host ${node1},${node2} --oversubscribe microdriver 1 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 12 --host ${node1},${node2} --oversubscribe microdriver 2 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 12 --host ${node1},${node2} --oversubscribe microdriver 3 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 12 --host ${node1},${node2} --oversubscribe microdriver 4 100 165
# 6x1
mpirun -x PATH -x LD_LIBRARY_PATH --np 6 --host ${node1} --oversubscribe microdriver 0 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 6 --host ${node1} --oversubscribe microdriver 1 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 6 --host ${node1} --oversubscribe microdriver 2 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 6 --host ${node1} --oversubscribe microdriver 3 100 165
mpirun -x PATH -x LD_LIBRARY_PATH --np 6 --host ${node1} --oversubscribe microdriver 4 100 165
