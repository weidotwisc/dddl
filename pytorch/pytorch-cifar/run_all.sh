if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi
if [ $# -ne 2 ]; then 
    echo "illegal number of parameters"
    echo "$0 sync_mode batch_size"
    exit 1
fi
sync_mode=$1
bs=$2
sync_name=""


if [[ "${sync_mode}" -eq 2 ]]; then
    sync_name="sync_nccl"
elif [[ "${sync_mode}" -eq 3 ]]; then
    sync_name="dpsgd"
elif [[ "${sync_mode}" -eq 5 ]]; then
    sync_name="sync_mpi"
else
    echo "unsupported sync_mode ${sync_mode}"
    exit 1
fi

# note dpn92, shufflenetg2 memory wont fit
# senet18 converge to 10% preactresnet,  converge to 10%
declare -a models=("efficientnetb0" "vgg" "resnet"  
"googlenet" "mobilenet" "mobilenetv2" 
"densenet" "shufflenet" "resnext"
"preactresnet" "senet18")

# declare -a models=("vgg" "resnet"  
# "googlenet" "mobilenet" "mobilenetv2" 
# "densenet" "shufflenet" "resnext"
# "senet18")

# declare -a models=("efficientnetb0")

mkdir -p ${sync_name}
pushd ${sync_name}

for i in "${models[@]}"
do
   echo "$i"
   mkdir -p ${i}
   pushd ${i}
   ${DLCOMM_HOME}/pytorch/pytorch-cifar/prepare.sh
   cp ../../run.sh ./
   ./run.sh $i $sync_mode $bs
   popd
done

popd

