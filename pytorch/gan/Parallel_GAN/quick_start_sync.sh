python -m torch.distributed.launch --nproc_per_node 1 train_sim_sync.py --batch-size 64 --epochs 2010  --disc_iters 1 --progress --lr 2e-4 --optimistic --ngpus 1 

