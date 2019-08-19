#!/usr/bin/env python3

'''
Executable script for training a Wasserstein GAN on CIFAR-10 data.
'''

import os
import argparse

import torch
from torch.utils.data import DataLoader
from torch import optim
import torch.nn.functional as F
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
from optimistic_adam.optim import OAdam, OSGD
def calculate_disc_gradients(discriminator, generator, real_var, lipschitz_constraint, strength):
    '''Calculate gradients and loss for the discriminator.'''

    # Enable gradient calculations for discriminator parameters
    for param in discriminator.parameters():
        param.requires_grad = True

    # Set discriminator parameter gradients to zero
    discriminator.zero_grad()

    #lipschitz_constraint.prepare_discriminator()

    real_out = discriminator(real_var)

    # Sample Gaussian noise input for the generator
    noise = torch.randn(real_var.size(0), 128).type_as(real_var)

    gen_out = generator(noise)
    fake_var = gen_out
    fake_out = discriminator(fake_var)

    #loss_penalty = lipschitz_constraint.calculate_loss_penalty(real_var, fake_var)

    #disc_loss = fake_out - real_out + loss_penalty
    loss_real = torch.mean(F.relu(1. - real_out))
    loss_fake = torch.mean(F.relu(1. + fake_out))
    disc_loss = loss_real + loss_fake
    disc_loss.backward()
    ortho(discriminator, strength)
    return disc_loss

def calculate_gen_gradients(discriminator, generator, batch_size, device, strength):
    '''Calculate gradients and loss for the generator.'''
    #batch_size = batch_size * 2
    # Disable gradient calculations for discriminator parameters
    global gen_loss_doc 
    for param in discriminator.parameters():
        param.requires_grad = False

    # Set generator parameter gradients to zero
    generator.zero_grad()

    # Sample Gaussian noise input for the generator
    noise = torch.randn(batch_size, 128).to(device=device)

    fake_var = generator(noise)
    fake_out = discriminator(fake_var).mean()

    gen_loss = -fake_out
    gen_loss_doc = gen_loss.detach()
    gen_loss.backward()
    ortho(generator, strength)
    return gen_loss

def loop_data_loader(data_loader):
    '''Create an infinitely looping generator for a data loader.'''

    while True:
        for batch in data_loader:
            yield batch

# Apply modified ortho reg to a model
# This function is an optimized version that directly computes the gradient,
# instead of computing and then differentiating the loss.
def ortho(model, strength=1e-4, blacklist=[]):
    if strength == 0:
        # no reason to waste time with calc 
        pass
    else:
      with torch.no_grad():
        for param in model.parameters():
          # Only apply this to parameters with at least 2 axes, and not in the blacklist
          if len(param.shape) < 2 or any([param is item for item in blacklist]):
            continue
          w = param.view(param.shape[0], -1)
          grad = (2 * torch.mm(torch.mm(w, w.t()) 
                  * (1. - torch.eye(w.shape[0], device=w.device)), w))
          param.grad.data += strength * grad.view(param.shape)

def parse_args():
    '''Parse command-line arguments.'''

    parser = argparse.ArgumentParser(description='WGAN model trainer.')
    parser.add_argument('--lr_decay', action='store_true' , help='cut Learning Rate')
    parser.add_argument( '--G_ortho', type=float, default=0.0004, 
      help='Modified ortho reg coefficient in G(default: %(default)s)')
    parser.add_argument( '--D_ortho', type=float, default=0.0004,
      help='Modified ortho reg coefficient in D (default: %(default)s)')
    parser.add_argument('--fid_samples', type=int, default=50000, metavar='N',
        help='number of samples used to calculate fid (default=50000)')
    parser.add_argument('--fid_every', type=int, default=5, metavar='N',
        help='number of epochs between fid calc (default=5)')
    parser.add_argument('--epochs', type=int, default=1000, metavar='N',
        help='number of epochs to train (default=1000)')
    parser.add_argument('--gen_iters', type=int, default=100, metavar='N',
        help='generator iterations per epoch (default=100)')
    parser.add_argument('--seed', type=int, default=1234, metavar='N',
        help='set random seed')
    parser.add_argument('--disc_iters', type=int, default=5, metavar='N',
        help='discriminator iterations per generator iteration (default=5)')
    parser.add_argument('--batch_size', type=int, default=64, metavar='N',
        help='input batch size (default=64)')
    parser.add_argument('--disc_lr', type=float, default=2e-4, metavar='LR',
        help='discriminator learning rate (default=2e-4)')
    parser.add_argument('--gen_lr', type=float, default=2e-4, metavar='LR',
        help='generator learning rate (default=2e-4)')
    parser.add_argument('--use_torch', action='store_true',
        help='use torch for fid calculation (gpu implementation)')
    parser.add_argument('--adam', action='store_true',
        help='use adam instead of SGD')
    parser.add_argument('--optimistic', action='store_true',
        help='use optimistic optimization')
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

    args = parser.parse_args()

    return args

def get_rate(optimizer):
    for params in optimizer.param_groups:

        return params['lr']
def main():
    '''Main entrypoint function for training.'''

    fig, ax = plt.subplots(2, 2, figsize=(6,6))
    ax[0][0].set_title('FID')
    ax[0][1].set_title('IS')
    ax[1][0].set_title('DISC_Loss')
    ax[1][1].set_title('Gen_Loss')
    # Parse command-line arguments
    args = parse_args()

    if args.restart is True:
        pass
    else:
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        np.random.seed(args.seed)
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

    dataroot='/speech7/multimodal/datasets/cifar10'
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
    if args.optimistic:
        if args.adam:
            optim_gen = OAdam(generator.parameters(), lr=args.gen_lr, betas=(0.0, 0.999))
            optim_disc = OAdam(discriminator.parameters(), lr=args.disc_lr, betas=(0.0, 0.999))
            print('Using OAdam')
        else:
            optim_gen = OSGD(generator.parameters(), lr=args.gen_lr)
            optim_disc = OSGD(discriminator.parameters(), lr=args.disc_lr)
            print('Using OSGD')
    else:
        if args.adam:
            optim_gen = optim.Adam(generator.parameters(), lr=args.gen_lr, betas=(0.0, 0.999))
            optim_disc = optim.Adam(discriminator.parameters(), lr=args.disc_lr, betas=(0.0, 0.999))
            print('Using Adam')
        else:
            optim_gen = optim.SGD(generator.parameters(), lr=args.gen_lr)
            optim_disc = optim.SGD(discriminator.parameters(), lr=args.disc_lr)
            print('Using SGD')

    lamb = lambda epoch:  max(0, 1-epoch/args.iters)
    lamb1 = lambda epoch:  max(0, 1-epoch/args.iters)
    gen_scheduler = lr_scheduler.LambdaLR(optim_gen, lr_lambda=lamb)
    disc_scheduler = lr_scheduler.LambdaLR(optim_disc, lr_lambda=lamb1)

    # Run the main training loop
    if args.restart is True:
        gen_checkpoint = torch.load(os.path.join('out', 'generator.pth'))
        disc_checkpoint = torch.load(os.path.join('out', 'discriminator.pth'))
        disc_scheduler.load_state_dict(disc_checkpoint['disc_sched'])
        gen_scheduler.load_state_dict(gen_checkpoint['gen_sched'])
        optim_disc.load_state_dict(disc_checkpoint['optim_state'])
        optim_gen.load_state_dict(gen_checkpoint['optim_state'])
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
        generator.train()
        discriminator.train()
        avg_disc_loss = 0
        avg_gen_loss = 0

        for gen_iter in range(args.gen_iters):
            # Train the discriminator (aka critic)
            for _ in range(args.disc_iters):
                real_var, real_label = next(inf_train_data)
                real_var = real_var.to(device=args.device)

                disc_loss = calculate_disc_gradients(
                    discriminator, generator, real_var, lipschitz_constraint, args.D_ortho)
                avg_disc_loss += disc_loss.item()
                optim_disc.step()

            # Train the generator
            gen_loss = calculate_gen_gradients(discriminator, generator, args.batch_size, args.device, args.G_ortho)
            avg_gen_loss += gen_loss_doc.item()
            optim_gen.step()
            if args.lr_decay:
                gen_scheduler.step()
                disc_scheduler.step()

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
                'disc_sched' : disc_scheduler.state_dict(),
                'model_state': discriminator.state_dict(),
                'optim_state': optim_disc.state_dict(),
            }, os.path.join('out', 'discriminator_FID_{:.2f}.pth'.format(FID)))

            # Save the generator weights and optimiser state
            torch.save({
                'epoch': epoch + 1,
                'model_state'   : generator.state_dict(),
                'optim_state'   : optim_gen.state_dict(),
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

        gen_lr = get_rate(optim_gen)
        # Print loss metrics for the last batch of the epoch
        print('Epoch {:4d}: disc_loss={:8.4f}, gen_loss={:8.4f}, gen_lr={:8.8f}'.format(
            epoch, avg_disc_loss, avg_gen_loss, gen_lr))

        # Save the discriminator weights and optimiser state
        torch.save({
            'epoch': epoch + 1,
            'model_state': discriminator.state_dict(),
            'disc_sched' : disc_scheduler.state_dict(),
            'optim_state': optim_disc.state_dict(),
        }, os.path.join('out', 'discriminator.pth'))

        # Save the generator weights and optimiser state
        torch.save({
            'epoch': epoch + 1,
            'model_state'   : generator.state_dict(),
            'optim_state'   : optim_gen.state_dict(),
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
