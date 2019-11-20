
(mpirun -x NCCL_IB_DISABLE=1 -x PATH -x LD_LIBRARY_PATH --oversubscribe --host d11,d12,d13,d14 -n 32 python classify/train_weiz.py --config classify/configs/f48_weiz_32gpus.yaml > 32gpus_bs32.stdout) &> 32gpus_bs32.stderr


