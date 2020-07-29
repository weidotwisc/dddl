if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi
cp ${DLCOMM_HOME}/pytorch/rnnt/train/*.py ./
cp -r ${DLCOMM_HOME}/pytorch/rnnt/train/warp_transducer ./
ln -s ${DLCOMM_HOME}/pytorch/rnnt/train/0.rnn ./
ln -s ${DLCOMM_HOME}/pytorch/rnnt/train/data ./
