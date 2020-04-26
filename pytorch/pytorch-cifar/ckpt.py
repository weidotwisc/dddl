import os
import sys
import torch
import cfg
import os.path
from os import path
def get_ckpt_file_path(epoch, rank, ckpt_path):
    ckpt_file_path = ckpt_path +'/ckpt' +'_r_'+str(rank)+'_e'+str(epoch)+'.pth'
    return ckpt_file_path

def save_a_ckpt(net, optimizer, epoch, rank, ckpt_dir_path):
    # step 1 setup the file path
    if not os.path.isdir(ckpt_dir_path):
        os.mkdir(ckpt_dir_path)
    ckpt_file_path = get_ckpt_file_path(epoch, rank, ckpt_dir_path)
    
    # step 2 set up the state
    state={
        'net': net.state_dict(),
        'optimizer':optimizer.state_dict(),
        'rng':torch.get_rng_state(),
        'curng':torch.cuda.get_rng_state(),
        }
    torch.save(state, ckpt_file_path)
    

def load_a_ckpt(net, optimizer, epoch, rank, ckpt_dir_path):
    ckpt_file_path = get_ckpt_file_path(epoch, rank, ckpt_dir_path)
    if path.exists(ckpt_file_path) is False:
        print(ckpt_file_path + " doesn't exist")
        sys.exit(-1)
    state = torch.load(ckpt_file_path)
    net.load_state_dict(state['net'])
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['rng'])
    torch.cuda.set_rng_state(state['curng'])
    
def load_a_model(net, ckpt_file_path):
    if path.exists(ckpt_file_path) is False:
        print(ckpt_file_path + " doesn't exist")
        sys.exit(-1)
    state = torch.load(ckpt_file_path)
    net.load_state_dict(state['net'])
    
