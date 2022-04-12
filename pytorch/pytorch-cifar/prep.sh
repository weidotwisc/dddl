if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi


yes | cp ${DLCOMM_HOME}/pytorch/pytorch-cifar/*.py ./
yes | cp -r ${DLCOMM_HOME}/pytorch/pytorch-cifar/models ./
yes | cp ${DLCOMM_HOME}/pytorch/pytorch-cifar/run_f48.sh ./
ln -s ${DLCOMM_HOME}/pytorch/pytorch-cifar/data ./  # to fix, we should have a non specific data storage directory
