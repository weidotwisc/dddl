#!/usr/bin/env python3

'''
Executable script for training a Wasserstein GAN on CIFAR-10 data.
'''

import os
import argparse

import torch
from torch.utils.data import DataLoader
#from torch import optim
import torchvision.utils
from torch.optim import lr_scheduler
import torchvision.datasets as dset
import matplotlib.pyplot as plt
from wgan.model import Generator, Discriminator
from wgan import lipschitz, progress
import inception_utils
import functools
import big_utils as utils
import numpy as np
import time
from optimistic_adam.optim import OSGD
import pyblc
import cfg
rank=0
Nranks=1
def calculate_disc_gradients(discriminator, generator, real_var, lipschitz_constraint):
    '''Calculate gradients and loss for the discriminator.'''

    # Enable gradient calculations for discriminator parameters
    for param in discriminator.parameters():
        param.requires_grad = True

    # Set discriminator parameter gradients to zero
    discriminator.zero_grad()

    lipschitz_constraint.prepare_discriminator()

    real_out = discriminator(real_var).mean()

    # Sample Gaussian noise input for the generator
    noise = torch.randn(real_var.size(0), 128).type_as(real_var)

    with torch.no_grad():
        gen_out = generator(noise)
    fake_var = gen_out
    fake_out = discriminator(fake_var).mean()

    loss_penalty = lipschitz_constraint.calculate_loss_penalty(real_var, fake_var)

    disc_loss = fake_out - real_out + loss_penalty
    disc_loss.backward()
    return disc_loss

def calculate_gen_gradients(discriminator, generator, batch_size, device):
    '''Calculate gradients and loss for the generator.'''
    #batch_size = batch_size * 2
    # Disable gradient calculations for discriminator parameters
    for param in discriminator.parameters():
        param.requires_grad = False

    # Set generator parameter gradients to zero
    generator.zero_grad()

    # Sample Gaussian noise input for the generator
    noise = torch.randn(batch_size, 128).to(device=device)

    fake_var = generator(noise)
    fake_out = discriminator(fake_var).mean()

    gen_loss = -fake_out
    gen_loss.backward()
    return gen_loss

def loop_data_loader(data_loader):
    '''Create an infinitely looping generator for a data loader.'''

    while True:
        for batch in data_loader:
            yield batch

def parse_args():
    '''Parse command-line arguments.'''

    parser = argparse.ArgumentParser(description='WGAN model trainer.')
    parser.add_argument('--fid_samples', type=int, default=50000, metavar='N',
        help='number of samples used to calculate fid (default=50000)')
    parser.add_argument('--fid_every', type=int, default=25, metavar='N',
        help='number of epochs between fid calc (default=25)')
    parser.add_argument('--epochs', type=int, default=1000, metavar='N',
        help='number of epochs to train (default=1000)')
    parser.add_argument('--gen_iters', type=int, default=100, metavar='N',
        help='generator iterations per epoch (default=100)')
    parser.add_argument('--seed', type=int, default=1234, metavar='N',
        help='set random seed')
    parser.add_argument('--disc_iters', type=int, default=5, metavar='N',
        help='discriminator iterations per generator iteration (default=5)')
    parser.add_argument('--batch-size', type=int, default=64, metavar='N',
        help='input batch size (default=64)')
    parser.add_argument('--disc-lr', type=float, default=2e-4, metavar='LR',
        help='discriminator learning rate (default=2e-4)')
    parser.add_argument('--gen-lr', type=float, default=2e-4, metavar='LR',
        help='generator learning rate (default=2e-4)')
    parser.add_argument('--use_torch', action='store_true',
        help='use torch for fid calculation (gpu implementation)')
    parser.add_argument('--unimproved', default=False, action='store_true',
        help='disable gradient penalty and use weight clipping instead')
    parser.add_argument('--dataset', default='cifar10_stats.npz', help='path to stored cifar data')
    parser.add_argument('--n_classes', type=int, default=10, help='number of classes for conditional gan')
    parser.add_argument('--device', type=str, default='cuda', help='device to use for compute')
    parser.add_argument('--iters', type=int, default=100000, help='number of iters for decay')
    parser.add_argument('--no_fid', action='store_true' , help='turn off fid calc')
    parser.add_argument('--parallel', action='store_true' , help='turn on parrallel for fid')
    parser.add_argument('--restart', action='store_true' , help='restart training from most recent epoch')
    parser.add_argument('--progress', action='store_true' , help='print progress bar')
    parser.add_argument('--lr_decay', action='store_true' , help='cut Learning Rate')
    # added 2019-06-17 weiz and again rossja july 1 2019 #
    parser.add_argument('--dataroot', default='./datasets/cifar10', help='data directory where cifar wars stored')
    parser.add_argument('--sync_mode', type=int, default=0, help='sync mode, 0 is single learner mode, 1 is SSGD')
    # end of added 2019-06-17 weiz and again rossja july 1 2019#
    args = parser.parse_args()

    return args

def get_rate(optimizer):
    for params in optimizer.param_groups:

        return params['lr']
 
def bld_descr(model):
    L = []
    sz = 0
    print(">>>>>>>>>>>>>>>>>>>>")
    # for name, param in model.state_dict().items():
    for param in model.parameters():
        # print("  ~ "+name)
        if param.requires_grad:
            L.append(4*torch.numel(param))
            L.append(param.data_ptr())
            sz += 4*torch.numel(param)
    L = np.asarray(L,dtype=np.uint64)
    print(type(L))
    print(L)
    print("<<<<<<<<<<<<<<<<<<<<<")
    return L,sz
    
def flatten_and_bcast(net):
    wdscr,bsize = bld_descr(net)
    print("Prep buf for number of bytes in parameters "+str(bsize))
    bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
    pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
    return wdscr,bsize,bhdld

def scale_parms(model,factor):
    # for name, param in model.state_dict().items():
    for param in model.parameters():
        if param.requires_grad or True: # 2019-08-18, weiz, note we set or True because the set gradients to false when train another model
            param.data.mul_(factor)
            
def allreduce(net, wdscr, bsize, bhdld):
    pyblc.sncGatherBuffers(wdscr,bhdld)    
    pyblc.sncN2Allreduce(bhdld,int(bsize/4),0)
    pyblc.sncDistribBuffers(wdscr,bhdld)
    scale_parms(net,float(1.0/Nranks))

def get_grad_norm(model):
    total_norm = 0
    for params in model.parameters():
        params_norm = params.grad.norm(2)
        total_norm += params_norm.item()**2
    return total_norm ** (1./2)
    
gen_wdscr=[]
gen_bsize=0
gen_bhdld=0
disc_wdscr=[]
disc_bsize=0
disc_bhdld=0

def init_mpi():
    global rank # sick python scoping
    global Nranks
    print("init mpi ...")
    pyblc.sncInitMPI("dummystring")
    rank = pyblc.sncQRank()
    Nranks = pyblc.sncQNranks()
    print("Nranks in init_mpi ", Nranks)
    if "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
        locrank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
        print("Setting device to "+str(locrank))
        gpuid = locrank
        # print("setting cuda visible devices to "+str(gpuid))
        # os.environ["CUDA_VISIBLE_DEVICES"] = str(gpuid)
        torch.cuda.set_device(gpuid)
        print("torch device set to: "+str(torch.cuda.current_device()))

def main():
    '''Main entrypoint function for training.'''

    fig, ax = plt.subplots(2, 2, figsize=(6,6))
    ax[0][0].set_title('FID')
    ax[0][1].set_title('IS')
    ax[1][0].set_title('DISC_Loss')
    ax[1][1].set_title('Gen_Loss')
    # Parse command-line arguments
    args = parse_args()
    print("args.sync_mode ", args.sync_mode)
    if(args.sync_mode != cfg.SINGLE):
        init_mpi()
    if args.restart is True:
        pass
    else:
        if(args.sync_mode == cfg.SINGLE):
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed(args.seed)
            np.random.seed(args.seed)
        else:
            torch.manual_seed(rank)
            torch.cuda.manual_seed(rank)
            np.random.seed(rank)

        fid_list       = []
        is_list        = []
        disc_loss_list = []
        epoch_list     = []
        gen_loss_list  = []
    # Create directory for saving outputs
    os.makedirs('out', exist_ok=True)
    os.makedirs('figures', exist_ok=True)

    transform = torchvision.transforms.Compose([
                               torchvision.transforms.Resize(32),
                               torchvision.transforms.ToTensor(),
                               torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) ])

    dataroot= args.dataroot
    dataset     = dset.CIFAR10(root=dataroot, download=False, transform=transform)
    val_dataset = dset.CIFAR10(root=dataroot, train=False,   transform=transform) 

    assert dataset
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size,
                                             shuffle=True, num_workers=int(4))
    val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=10*args.batch_size,
                                             shuffle=True, num_workers=int(4), drop_last=False) # only fw pass


    get_inception_metrics = inception_utils.prepare_inception_metrics(args.dataset, args.parallel, args.no_fid)
    data_iter = iter(dataloader)
    # Initialise CIFAR-10 data loader
    inf_train_data = loop_data_loader(dataloader)

    # Build neural network models and copy them onto the GPU
    generator = Generator().to(device=args.device)
    discriminator = Discriminator().to(device=args.device)

    # Select which Lipschitz constraint to use
    if args.unimproved:
        lipschitz_constraint = lipschitz.WeightClipping(discriminator)
    else:
        lipschitz_constraint = lipschitz.GradientPenalty(discriminator)

    # Initialise the parameter optimisers
    #optim_all = OSGD([{'params':generator.parameters()}, {'params':discriminator.parameters()}], lr=2e-5, betas=(0.0, 0.9))
    optim_all = OSGD([{'params':generator.parameters()}, {'params':discriminator.parameters()}], lr=2e-4)
    lamb = lambda epoch:  max(0, 1-epoch/(args.epochs*args.gen_iters))
    gen_scheduler = lr_scheduler.LambdaLR(optim_all, lr_lambda=lamb)

    # Run the main training loop
    if args.restart is True:
        gen_checkpoint = torch.load(os.path.join('out', 'generator.pth'))
        disc_checkpoint = torch.load(os.path.join('out', 'discriminator.pth'))
        gen_scheduler.load_state_dict(gen_checkpoint['gen_sched'])
        optim_all.load_state_dict(gen_checkpoint['optim_state'])
        discriminator.load_state_dict(disc_checkpoint['model_state'])
        generator.load_state_dict(gen_checkpoint['model_state'])
        np.random.set_state(gen_checkpoint['np_rng'])
        torch.set_rng_state(gen_checkpoint['torch_rng'])
        torch.cuda.set_rng_state(gen_checkpoint['torch_cuda_rng'])
        print('Loading from epoch {}'.format(gen_checkpoint['epoch']))
        start_epoch = gen_checkpoint['epoch']
        fid_list = gen_checkpoint['fid_loss']
        is_list = gen_checkpoint['is_loss']
        gen_loss_list = gen_checkpoint['gen_loss']
        disc_loss_list = gen_checkpoint['disc_loss']
        epoch_list = [i for i in range(len(disc_loss_list))]
    else:
        start_epoch = 0

        print('starting from epoch {}'.format(start_epoch))
    for epoch in range(start_epoch, args.epochs+start_epoch):
        if(epoch == start_epoch and args.sync_mode == cfg.SYNC):
            gen_wdscr, gen_bsize, gen_bhdld = flatten_and_bcast(generator)
            disc_wdscr, disc_bsize, disc_bhdld = flatten_and_bcast(discriminator)
            
        generator.train()
        discriminator.train()
        avg_disc_loss = 0
        avg_gen_loss = 0

        optim_all.zero_grad()
        for gen_iter in range(args.gen_iters):
            # Train the discriminator (aka critic)

            real_var, real_label = next(inf_train_data)
            real_var = real_var.to(device=args.device)
            #calc disc loss
            for param in discriminator.parameters():
                param.requires_grad = True

            for param in generator.parameters():
                param.requires_grad = False

            # Set discriminator parameter gradients to zero
            discriminator.zero_grad()

            lipschitz_constraint.prepare_discriminator()

            real_out = discriminator(real_var).mean()

            # Sample Gaussian noise input for the generator

            noise = torch.randn(real_var.size(0), 128, requires_grad=True).type_as(real_var)
            with torch.no_grad():
                gen_out = generator(noise)

            fake_var = gen_out
            fake_out = discriminator(fake_var).mean()

            loss_penalty = lipschitz_constraint.calculate_loss_penalty(real_var, fake_var)

            disc_loss = fake_out - real_out + loss_penalty
            disc_loss.backward()
            generator.zero_grad()



            # Train the generator
            for param in discriminator.parameters():
                param.requires_grad = False

            for param in generator.parameters():
                param.requires_grad = True
            # Set generator parameter gradients to zero

            # Sample Gaussian noise input for the generator
            noise = torch.randn(args.batch_size, 128, requires_grad=True).to(device=args.device)

            fake_var = generator(noise)
            fake_out = discriminator(fake_var).mean()

            gen_loss = -fake_out
            gen_loss.backward()

            optim_all.step()
            
            avg_disc_loss += disc_loss.item()
            avg_gen_loss += gen_loss.item()

            if(args.sync_mode == cfg.SYNC):
                allreduce(generator, gen_wdscr, gen_bsize, gen_bhdld)
                allreduce(discriminator, disc_wdscr, disc_bsize, disc_bhdld)

            if args.lr_decay:
                gen_scheduler.step()

            # Save generated images
            torchvision.utils.save_image((generator.last_output.cpu() + 1) / 2,
                'out/samples.png', nrow=8, range=(-1, 1))

            # Advance the progress bar
            if args.progress:
                progress.bar(gen_iter + 1, args.gen_iters,
                    prefix='Epoch {:4d}'.format(epoch), length=30)

        # Calculate mean losses
        avg_disc_loss /= args.gen_iters * args.disc_iters
        avg_gen_loss /= args.gen_iters

        disc_loss_list.append(avg_disc_loss)
        gen_loss_list.append(avg_gen_loss)
        epoch_list.append(epoch)

        

        if epoch % args.fid_every == 0 and epoch > 2:
            z_, y_ = utils.prepare_z_y(args.batch_size, 128, args.n_classes, 'cuda', fp16=False)
            sample = functools.partial(utils.sample, G=generator, z_=z_, y_=y_, config=False)
            stuff = time.time()
            IS_mean, IS_std, FID = get_inception_metrics(sample, args.fid_samples, num_splits=10, use_torch=args.use_torch)
            print('The time to calculate FID is {:.2f} seconds'.format(time.time()-stuff))
            print('FID for epoch {} is {}'.format(epoch, FID))
            print('IS_mean for epoch {} is {}'.format(epoch, IS_mean))
            print('IS_std for epoch {} is {}'.format(epoch, IS_std))
            fid_list.append(FID)
            is_list.append(IS_mean)
            ax[0][0].plot([args.fid_every*i for i in range(len(fid_list))], fid_list)
            ax[0][1].plot([args.fid_every*i for i in range(len(is_list))], is_list)
            ax[1][0].plot(epoch_list, disc_loss_list)
            ax[1][1].plot(epoch_list, gen_loss_list)
            fig.tight_layout()
            fig.savefig('./figures/figures_epoch_{}'.format(epoch), bbox_inches='tight')

            # Save the discriminator weights and optimiser state
            torch.save({
                'epoch': epoch + 1,
                'model_state': discriminator.state_dict(),
            }, os.path.join('out', 'discriminator_FID_{:.2f}.pth'.format(FID)))

            # Save the generator weights and optimiser state
            torch.save({
                'epoch': epoch + 1,
                'model_state'   : generator.state_dict(),
                'optim_state'   : optim_all.state_dict(),
                'gen_sched'     : gen_scheduler.state_dict(),
                'torch_rng'     : torch.get_rng_state(),
                'torch_cuda_rng': torch.cuda.get_rng_state(),
                'np_rng'        : np.random.get_state(),
                'disc_loss'     : disc_loss_list,  
                'gen_loss'      : gen_loss_list,  
                'fid_loss'      : fid_list,  
                'is_loss'      : is_list,  
                'epoch_list'    : epoch_list,  
            }, os.path.join('out', 'generator_FID_{:.2f}.pth').format(FID))

        gen_lr = get_rate(optim_all)
        # Print loss metrics for the last batch of the epoch
        print('Epoch {:4d}: disc_loss={:8.4f}, gen_loss={:8.4f}, gen_lr={:8.8f}'.format(
            epoch, avg_disc_loss, avg_gen_loss, gen_lr))

        # Save the discriminator weights and optimiser state
        torch.save({
            'epoch': epoch + 1,
            'model_state': discriminator.state_dict(),
        }, os.path.join('out', 'discriminator.pth'))

        # Save the generator weights and optimiser state
        torch.save({
            'epoch': epoch + 1,
            'model_state'   : generator.state_dict(),
            'optim_state'   : optim_all.state_dict(),
            'gen_sched'     : gen_scheduler.state_dict(),
            'torch_rng'     : torch.get_rng_state(),
            'torch_cuda_rng': torch.cuda.get_rng_state(),
            'np_rng'        : np.random.get_state(),
            'disc_loss'     : disc_loss_list,  
            'gen_loss'      : gen_loss_list,  
            'fid_loss'      : fid_list,  
            'is_loss'      : is_list,  
            'epoch_list'    : epoch_list,  
        }, os.path.join('out', 'generator.pth'))

if __name__ == '__main__':
    main()
