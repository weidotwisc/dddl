#!/usr/bin/env bash
if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi
if [[ $# -ne 3 ]]; then
    echo "Illegal number of parameters"
    echo "$0 model lr epoch"
    echo "e.g. $0 vgg11_bn 0.1 15"
    exit 2
fi

model=$1
lr=$2
epochs=$3

                                                                                              
for i in 10.24 5.12 2.56 1.28 0.64 0.32 0.16 0.08 0.04 0.02 0.0064 0.0032 0.0004 0.0001                           
do
	echo "noise: $i"
	echo "epoch: $epochs"
	mkdir -p "noise${i}_epochs${epochs}"
	pushd noise${i}_epochs${epochs}
	${DLCOMM_HOME}/pytorch/imagenet/prep.sh
	cp ${DLCOMM_HOME}/pytorch/imagenet/scripts/run_dpt_warmup_noise.sh ./
	# echo "$0 model_name accumulation_steps lr epochs noise_sigma"
	./run_dpt_warmup_noise.sh $model 32 $lr $epochs $i # weiz 2021-01-24, we use accmulate_steps 32, so we stick to BS=256*32=8192 setup
	popd
done
