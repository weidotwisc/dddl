#!/usr/bin/env bash
if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi
if [ $# -ne 1 ]; then 
    echo "illegal number of parameters"
    echo "$0 num_of_learners (e.g., 8, 16)"
    exit 1
fi
L=$1
rm -fr acc_raw*.log
rm -fr acc*.log
grep "* Acc" log.stdout | cut -d' ' -f7 | xargs -L $L > acc_raw_top5.log
python ${DLCOMM_HOME}/pytorch/imagenet/process_log.py acc_raw_top5.log
mv acc.log acc_top5.log
grep "* Acc" log.stdout | cut -d' ' -f5 | xargs -L $L > acc_raw.log
python ${DLCOMM_HOME}/pytorch/imagenet/process_log.py acc_raw.log
