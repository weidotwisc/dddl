if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi


cp ${DLCOMM_HOME}/pytorch/pytorch-cifar/*.py ./
cp -r ${DLCOMM_HOME}/pytorch/pytorch-cifar/models ./
ln -s /mnt/glusterfs/GVolStrp1/userhomes/weiz/dddl/pytorch/pytorch-cifar/data ./  # to fix, we should have a non specific data storage directory
