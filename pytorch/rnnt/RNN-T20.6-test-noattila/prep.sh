if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi
cp ${DLCOMM_HOME}/pytorch/rnnt/RNN-T20.6-test-noattila/*.py ./
cp ${DLCOMM_HOME}/pytorch/rnnt/RNN-T20.6-test-noattila/*.txt ./
ln -s ${DLCOMM_HOME}/pytorch/rnnt/RNN-T20.6-test-noattila/data_ch ./
ln -s ${DLCOMM_HOME}/pytorch/rnnt/RNN-T20.6-test-noattila/data_swb ./
ln -s ${DLCOMM_HOME}/pytorch/rnnt/RNN-T20.6-test-noattila/input ./
ln -s ${DLCOMM_HOME}/pytorch/rnnt/RNN-T20.6-test-noattila/sdir ./
cp ${DLCOMM_HOME}/pytorch/rnnt/RNN-T20.6-test-noattila/decode_*.sh ./



