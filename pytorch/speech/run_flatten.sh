export OMP_NUM_THREADS=4
mkdir -p ./perf_log
for((i=0;i<1;i=i+1))
do
    (mpirun -x DDL_OPTIONS="-mode b:4x4" -x PATH -x LD_LIBRARY_PATH -np 8  python trainiter_flatten.py --itr $i --part 0 --partN 1 --lr 1.0 --log DEBUG --anneal 10  --batch 256 --syncmode 11 > epoch$i.stdout) &> epoch$i.stderr
    #(mpirun -x DDL_OPTIONS="-mode b:4x4" -x PATH -x LD_LIBRARY_PATH --rankfile ./f48-sm1.8GPUs.rf  python trainiter_flatten.py --itr $i --part 0 --partN 1 --lr 1.0 --log DEBUG --anneal 10  --batch 256 --syncmode 10 > epoch$i.stdout) &> epoch$i.stderr
done
