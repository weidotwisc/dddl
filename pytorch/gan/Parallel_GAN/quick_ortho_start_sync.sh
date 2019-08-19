python -m torch.distributed.launch --nproc_per_node 1 train_ortho_sim_sync.py --batch-size 512 --epochs 2010  --disc_iters 1 --progress --lr 2e-4 --ngpus 1 --G_ortho 0.0 --D_ortho 1e-4 --optimistic

