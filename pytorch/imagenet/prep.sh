#!/usr/bin/env bash
if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi


yes | cp ${DLCOMM_HOME}/pytorch/imagenet/*.py ./
# yes | cp ${DLCOMM_HOME}/pytorch/imagenet/run*.sh ./