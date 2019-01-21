mkdir -p CHECKPOINTS
(mpirun -x PATH -x LD_LIBRARY_PATH --oversubscribe -n 8 python pyt_u_app_rob.py train CHECKPOINTS/ /mnt/glusterfs/GVolStrp1/IMAGENET_1k_RAW/cs_listtrainfiles.txt 320000 32 100000 0.1 8 100000 > log.stdout) &> log.stderr
