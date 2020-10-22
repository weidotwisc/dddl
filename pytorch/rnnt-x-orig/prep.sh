if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi
yes | cp ${DLCOMM_HOME}/pytorch/rnnt-x-orig/*.py ./
cp -r ${DLCOMM_HOME}/pytorch/rnnt-x-orig/warp_transducer ./
mkdir -p data
ln -s /mnt/nfs/d3nvme0/userhomes/weiz/data/rnnt-swb300/0.rnn ./
ln -s /mnt/nfs/d3nvme0/userhomes/weiz/data/rnnt-swb300/trn.hdf5.* ./data
