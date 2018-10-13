export OMP_NUM_THREADS=4
mkdir -p ./perf_log
for((i=0;i<1;i=i+1))
do
    (mpirun -x DDL_OPTIONS="-mode b:4x4" -x PATH -x LD_LIBRARY_PATH --rankfile ./rank_file_d5_d6_d7_d9  python trainiter.py --itr $i --part 0 --partN 1 --lr 1.0 --log DEBUG --anneal 10  --batch 160 --syncmode 8> epoch$i.stdout) &> epoch$i.stderr
done
