if [[ -z "${DLCOMM_HOME}" ]]; 
then
    echo "ENV DLCOMM_HOME must be set"
    exit 1
fi
if [ $# -ne 2 ]; then 
    echo "illegal number of parameters"
    echo "$0 epoch_id rnn_path"
    exit 1
fi
epoch_id=$1
rnn_path=$2
python test.py -j 0 -n 1 -t Hub5.2000 $epoch_id $rnn_path charlist_george.txt &
python test.py -j 0 -n 1 -t Hub5.2000.ch $epoch_id $rnn_path charlist_george.txt 
wait

