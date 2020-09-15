if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi


yes | cp ${DLCOMM_HOME}/pytorch/speech/*.py ./
yes | cp ${DLCOMM_HOME}/pytorch/speech/run.sh ./
