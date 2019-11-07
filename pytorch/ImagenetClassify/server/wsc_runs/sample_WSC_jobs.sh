#!/bin/bash
export JSBIN=/opt/ibm/spectrum_mpi/jsm_pmix/bin/
nodes=1
ppn=1
let nmpi=$nodes*$ppn

#--------------------------------------
rank=0 
cat >output/resnext_${rank}.job <<EOF
#BSUB -o output/resnext_${rank}.out
#BSUB -e output/resnext_${rank}.err
#BSUB -nnodes ${nodes}
#BSUB -core_isolation y
#BSUB -step_cgroup y
#BSUB -q excl
#BSUB -W 15

#---------------------------------------
ulimit -s 10240
export OMP_NUM_THREADS=1
#unset CUDA_VISIBLE_DEVICES

${JSBIN}/jsrun -r ${ppn}  -c 10 -n ${nmpi} -g 6  -D CUDA_VISIBLE_DEVICES \
nohup python -u classify/train_dist.py \

--multiprocessing-distributed --world-size 4 --rank 0 --dist-url tcp://127.0.0.1:5005 \
--model_dir output/resnext_${rank} --config classify/configs/config_imagenet22k_WSC.yaml &>output/nohup-resnext_${rank}.log

EOF
#---------------------------------------
bsub  -alloc_flags "gpu" -W 1200  <output/resnext_${rank}.job


#--------------------------------------
for rank in 1 2 3 
do 
cat >output/resnext_${rank}.job <<EOF
#BSUB -o output/resnext_${rank}.out
#BSUB -e output/resnext_${rank}.err
#BSUB -nnodes ${nodes}
#BSUB -core_isolation y
#BSUB -step_cgroup y
#BSUB -q excl
#BSUB -W 15

#---------------------------------------
ulimit -s 10240
export OMP_NUM_THREADS=1
#unset CUDA_VISIBLE_DEVICES

${JSBIN}/jsrun -r ${ppn}  -c 10 -n ${nmpi} -g 6  -D CUDA_VISIBLE_DEVICES \
nohup python -u classify/train_dist.py \
--multiprocessing-distributed --world-size 4 --rank ${rank} --dist-url tcp://10.3.1.3:5005 \
--model_dir output/resnext_${rank} --config classify/configs/config_imagenet22k_WSC.yaml &>output/nohup-resnext_${rank}.log

EOF
#---------------------------------------
bsub  -alloc_flags "gpu" -W 1200  <output/resnext_${rank}.job

done 

