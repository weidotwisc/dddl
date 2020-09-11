run()
{
    dir_str=$1
    sync_mode=$2
    ./run_all.sh $sync_mode 512
}


run dpsgd 3
run sync 2
