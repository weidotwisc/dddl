from __future__ import division
import argparse
import os
import sys 
import time
import datetime
import torch.distributed as dist
from torch.distributed import ReduceOp
import torchvision.models as models

import torch
import torchvision
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.utils.data.distributed import DistributedSampler
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torchvision.datasets as datasets
import yaml
from tensorboardX import SummaryWriter

from CVdevKit.core import (load_state_ckpt, load_state, save_checkpoint, LRScheduler)
from CVdevKit.dataset.imagenet_dataset import ColorAugmentation, ImagenetDataset
import logging

# change dir to the repo root directory

cwd = os.chdir(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
sys.path.insert(0, r'./')

from classify.resnet import resnext101_32x8d, resnext101_32x16d
from classify.blresnext import blresnext_model 

from torch.utils.data.dataloader import default_collate
from utils import ImageFilelist, filter_collate, create_exp_dir, count_parameters_in_MB
from scripts.thop.profile import profile
from scripts.thop.utils import clever_format

parser = argparse.ArgumentParser(
    description='Pytorch Imagenet Training')
parser.add_argument('--config', default='classify/configs/f48.yaml')
parser.add_argument("--local_rank", type=int)
parser.add_argument('--port', default=29500, type=int, help='port of server')
parser.add_argument('--world-size', default=1, type=int)
parser.add_argument('--rank', default=0, type=int)
parser.add_argument('--master_ip', default='127.0.0.1', type=str)
parser.add_argument('--model_dir', type=str)
args = parser.parse_args()


import os
import torch
import torch.multiprocessing as mp
import torch.distributed as dist

# export RANK=0
# export WORLD_SIZE=1

def init_dist(backend='nccl',
              master_ip='127.0.0.1',
              port=29500,
              rank=0,
              world_size=1):
    if mp.get_start_method(allow_none=True) is None:
        mp.set_start_method('spawn')
    os.environ['MASTER_ADDR'] = master_ip
    os.environ['MASTER_PORT'] = str(port)
    os.environ['RANK'] = str(rank) 
    os.environ['WORLD_SIZE'] = str(world_size)
    # rank = int(os.environ['RANK'])
    # world_size = int(os.environ['WORLD_SIZE'])
    num_gpus = torch.cuda.device_count()
    torch.cuda.set_device(rank % num_gpus)
    dist.init_process_group(backend=backend)
    return rank, world_size

def average_gradients(model):
    for param in model.parameters():
        if param.requires_grad and not (param.grad is None):
            dist.all_reduce(param.grad.data)

def broadcast_params(model):
    for p in model.state_dict().values():
        dist.broadcast(p, 0)

def main():
    global args, best_prec1, program_begin
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    for key in config:
        for k, v in config[key].items():
            setattr(args, k, v)

    model_dir = args.model_dir
    if args.rank == 0 and not os.path.exists(model_dir):
        os.makedirs(model_dir)

    if args.rank == 0:
        log_format = '%(asctime)s %(message)s'
        logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                            format=log_format, datefmt='%m/%d %I:%M:%S %p')
        fh = logging.FileHandler(os.path.join(args.model_dir, 'log_{d}.txt'.format(d=args.data_type)))
        fh.setFormatter(logging.Formatter(log_format))
        logging.getLogger().addHandler(fh)

        working_path = os.getcwd()
        logging.info('Working directory = %s', working_path)
        logging.info("args = %s", args)
    
 
    program_begin = time.time()
    rank, world_size = init_dist(master_ip=args.master_ip, port=args.port, rank=args.rank, world_size=args.world_size)
    print('Enabled distributed training. Rank is {}, word size is {}'.format(os.environ['RANK'], os.environ['WORLD_SIZE']))


    if args.evaluate:
        assert args.resume == True

    if args.data_type == 'imagenet1k':
        # IMAGENET_CLASSES = 1000
        IMAGENET_CLASSES = 21841
        print('In this debug mode, we want to check the complexity of adding more fully connected layers')
    elif args.data_type == 'imagenet22k':
        IMAGENET_CLASSES = 21841
    else:
        print('Please specify which imagenet dataset to use: 1k or 22k?')
        return

    print("=> creating model '{}'".format(args.arch))
    if args.arch == 'RandWireCNN': 
        model = RandWireCNN(args, num_classes= IMAGENET_CLASSES)
    elif args.arch in ['resnext101_32x8d', 'resnext101_32x16d'] :
        print('=> using network', args.arch, args.rank)
        # if args.pretrained: 
        #     print('Use pretrained')
        #     model = resnext101_32x8d()
        #     model.load_state_dict(torch.load('output/resnet18-5c106cde.pth'))
        # else:
        print('Training from scratch')
        if args.arch == 'resnext101_32x8d':
            model = resnext101_32x8d()
        else:
            model = resnext101_32x16d()
        model.fc = nn.Linear(2048, IMAGENET_CLASSES)
    elif args.arch in ['blresnext101_32x8d', 'blresnext101_64x4d'] :
        print('=> using big little network', args.arch, args.rank)
        if args.arch == 'blresnext101_32x8d':
            model = blresnext_model(basewidth=8, cardinality=32, num_classes=IMAGENET_CLASSES)
        elif args.arch == 'blresnext101_64x4d':
            model = blresnext_model(basewidth=4, cardinality=64, num_classes=IMAGENET_CLASSES)
        else:
            print('unrecognized big little net archetecture')
    else:
        model = models.__dict__[args.arch]()
        fc_in = model.fc.in_features
        model.fc = nn.Linear(fc_in, IMAGENET_CLASSES)

    '''Print basic model information'''
    print("param size = %f MB" % count_parameters_in_MB(model))
    input_profile = torch.randn(1, 3, 224, 224)
    flops, params = profile(model, inputs=(input_profile,), verbose=False)
    flops, params = clever_format([flops, params], "%.3f")
    out_s = ' '.join(['Flops:', flops, 'Network Size:', params])
    print(out_s)

    if args.profiling:
        return

    model.cuda()
    broadcast_params(model)

    # define loss function (criterion) and optimizer
    criterion = nn.CrossEntropyLoss().cuda()

    optimizer = torch.optim.SGD(model.parameters(), args.base_lr,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)

    # auto resume from a checkpoint
    start_epoch = args.start_epoch
    if args.resume:
        print('loading model from', args.checkpoint_path)
        load_state_ckpt(args.checkpoint_path, model)
    
    if args.rank == 0:
        writer = SummaryWriter(model_dir)
    else:
        writer = None


    cudnn.benchmark = True

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    if args.data_type == 'imagenet1k':
        train_dataset = datasets.ImageFolder(
            os.path.join(args.data_root, 'train'),
            transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]))

        val_dataset = datasets.ImageFolder(
            os.path.join(args.data_root, 'val'),
            transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                normalize,
            ]))
        imagenet_collate = default_collate
    else: # imagenet22k
        print('use imagenet 22k')
        train_dataset = ImageFilelist(root=os.path.join(args.data_root, 'images'),
                                      flist=os.path.join(args.data_root, 'brb.train0.5'),
                                      transform=transforms.Compose([
                                          transforms.RandomResizedCrop(224),
                                          transforms.RandomHorizontalFlip(),
                                          transforms.ToTensor(),
                                          normalize,
                                      ]))

        val_dataset = ImageFilelist(root=os.path.join(args.data_root, 'images'),
                                    flist=os.path.join(args.data_root, 'brb.val0.5'),
                                    transform=transforms.Compose([
                                        transforms.Resize(256),
                                        transforms.CenterCrop(224),
                                        transforms.ToTensor(),
                                        normalize,
                                    ]))

        imagenet_collate = filter_collate
        print(len(train_dataset)) 
        
    train_sampler = DistributedSampler(train_dataset)
    val_sampler = DistributedSampler(val_dataset)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=False, sampler=train_sampler, collate_fn=imagenet_collate)

    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=False, sampler=val_sampler, collate_fn=imagenet_collate)

    if args.evaluate:
        print('Evaluation on validation set')
        validate(val_loader, model, criterion, -1, writer)
        print('Evaluation done!')
        sys.stdout.flush()
        return

    niters = len(train_loader)

    best_prec1 = 0.
    
    lr_scheduler = LRScheduler(optimizer, niters, args)
    now = datetime.datetime.now()
    print('Start training ... ', now.strftime("%Y-%m-%d %H:%M"))
        
    for epoch in range(start_epoch, args.epochs):
        train_sampler.set_epoch(epoch)
        
        print('Epoch', epoch, ', start training')

        # train for one epoch
        train(train_loader, model, criterion, optimizer, lr_scheduler, epoch, writer)
        now = datetime.datetime.now()
        print('Epoch', epoch, 'training done', now.strftime("%Y-%m-%d %H:%M"))

        # evaluate on validation set
        prec1 = validate(val_loader, model, criterion, epoch, writer)
        now = datetime.datetime.now()
        print('Epoch', epoch, 'evaluation done', now.strftime("%Y-%m-%d %H:%M"))

        if rank == 0:
            # remember best prec@1 and save checkpoint
            is_best = prec1 > best_prec1
            best_prec1 = max(prec1, best_prec1)
            save_checkpoint(model_dir, {
                'epoch': epoch + 1,
                'model': args.config.rsplit('/',1)[-1].split('.yaml')[0],
                'state_dict': model.state_dict(),
                'best_prec1': best_prec1,
                'optimizer': optimizer.state_dict(),
            }, is_best)
    sys.stdout.flush()


def train(train_loader, model, criterion, optimizer, lr_scheduler, epoch, writer):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    
    data_mean = AverageMeter()
    data_max = AverageMeter()

    forward_mean = AverageMeter()
    forward_max = AverageMeter()

    backward_mean = AverageMeter()
    backward_max = AverageMeter()

    avg_grad_mean = AverageMeter()
    avg_grad_max = AverageMeter()

    step_mean = AverageMeter()
    step_max = AverageMeter()

    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # switch to train mode
    model.train()
    world_size = args.world_size
    rank = args.rank
    
    end = time.time()
    
    for i, (input, target) in enumerate(train_loader):
        sys.stdout.flush()
        lr_scheduler.update(i, epoch)
        # check how long it takes the workers to get ready 
        if i == 0: 
            print('Time elapsed since program is executed', time.time()-program_begin)
            print('learning rate is', lr_scheduler.learning_rate) 
            # measure data loading time
        
        t_data = time.time() - end # <<<< <<<< <<<< <<<<<<<< <<<<
        data_time.update(t_data)

        target = target.cuda(async=True)
        input_var = torch.autograd.Variable(input.cuda())
        target_var = torch.autograd.Variable(target)
        # compute output
        output = model(input_var)
        loss = criterion(output, target_var) / world_size
        # measure accuracy and record loss
        prec1, prec5 = accuracy(output, target, topk=(1, 5))
        
        reduced_loss = loss.data.clone()
        reduced_prec1 = prec1.clone() / world_size
        reduced_prec5 = prec5.clone() / world_size
        dist.all_reduce_multigpu([reduced_loss])
        dist.all_reduce_multigpu([reduced_prec1])
        dist.all_reduce_multigpu([reduced_prec5])
        losses.update(reduced_loss.item(), input.size(0))
        top1.update(reduced_prec1.item(), input.size(0))
        top5.update(reduced_prec5.item(), input.size(0)) 

        t_forward = time.time() - end # <<<< <<<< <<<< <<<<<<<< <<<< 

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()

        t_backward = time.time()  - end # <<<< <<<< <<<< <<<<<<<< <<<< 

        average_gradients(model)

        t_avg_grad = time.time()  - end # <<<< <<<< <<<< <<<<<<<< <<<< 

        optimizer.step()
        
        t_step = time.time()  - end # <<<< <<<< <<<< <<<<<<<< <<<< 

        if i>100: 
            batch_time.update(time.time() - end)
            # measure elapsed time in great details

            t_step = t_step - t_avg_grad 
            t_avg_grad = t_avg_grad - t_backward
            t_backward = t_backward - t_forward
            t_forward = t_forward - t_data 
            t_data = t_data

            t_step, t_avg_grad, t_backward, t_forward, t_data = \
            torch.tensor(t_step).cuda(), torch.tensor(t_avg_grad).cuda(), torch.tensor(t_backward).cuda(), torch.tensor(t_forward).cuda(), torch.tensor(t_data).cuda()
            
            reduced_data_mean = t_data.data.clone() / world_size
            reduced_forward_mean = t_forward.data.clone() / world_size
            reduced_backward_mean = t_backward.data.clone() / world_size
            reduced_avg_grad_mean = t_avg_grad.data.clone() / world_size
            reduced_step_mean = t_step.data.clone() / world_size
            reduced_data_max = t_data.data.clone()
            reduced_forward_max = t_forward.data.clone()
            reduced_backward_max = t_backward.data.clone()
            reduced_avg_grad_max = t_avg_grad.data.clone()
            reduced_step_max = t_step.data.clone()

            dist.all_reduce_multigpu([reduced_data_mean])
            dist.all_reduce_multigpu([reduced_data_max], ReduceOp.MAX)
            dist.all_reduce_multigpu([reduced_forward_mean])
            dist.all_reduce_multigpu([reduced_forward_max], ReduceOp.MAX)
            dist.all_reduce_multigpu([reduced_backward_mean])
            dist.all_reduce_multigpu([reduced_backward_max], ReduceOp.MAX)
            dist.all_reduce_multigpu([reduced_avg_grad_mean])
            dist.all_reduce_multigpu([reduced_avg_grad_max], ReduceOp.MAX)
            dist.all_reduce_multigpu([reduced_step_mean])
            dist.all_reduce_multigpu([reduced_step_max], ReduceOp.MAX)

            data_mean.update(reduced_data_mean.item())
            data_max.update(reduced_data_max.item())

            forward_mean.update(reduced_forward_mean.item())
            forward_max.update(reduced_forward_max.item())

            backward_mean.update(reduced_backward_mean.item())
            backward_max.update(reduced_backward_max.item())

            avg_grad_mean.update(reduced_avg_grad_mean.item())
            avg_grad_max.update(reduced_avg_grad_max.item())

            step_mean.update(reduced_step_mean.item())
            step_max.update(reduced_step_max.item())


        end = time.time()

        if i % args.print_freq == 0 and args.rank == 0:
            print('Epoch: [{0}][{1}/{2}]\t'
                  'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                  'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                  'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                  'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                epoch, i, len(train_loader), batch_time=batch_time,
                data_time=data_time, loss=losses, top1=top1, top5=top5))

            # print('Data MAX {data_max.val:.5f} ({data_max.avg:.5f})\t'
            #       'Data MEAN {data_mean.val:.5f} ({data_mean.avg:.5f})\t'
            #       'Forward MAX {forward_max.val:.5f} ({forward_max.avg:.5f})\t'
            #       'Forward MEAN {forward_mean.val:.5f} ({forward_mean.avg:.5f})\t\n'
            #       'Backward MAX {backward_max.val:.5f} ({backward_max.avg:.5f})\t'
            #       'Backward MEAN {backward_mean.val:.5f} ({backward_mean.avg:.5f})\t'
            #       'Ave Grad MAX {avg_grad_max.val:.5f} ({avg_grad_max.avg:.5f})\t'
            #       'Ave Grad MEAN {avg_grad_mean.val:.5f} ({avg_grad_mean.avg:.5f})\t\n'
            #       'Step MAX {step_max.val:.5f} ({step_max.avg:.5f})\t'
            #       'Step MEAN {step_mean.val:.5f} ({step_mean.avg:.5f})\t'.format(
            #           data_max=data_max, data_mean=data_mean, 
            #           forward_max=forward_max, forward_mean=forward_mean,
            #           backward_max=backward_max, backward_mean=backward_mean, 
            #           avg_grad_max=avg_grad_max, avg_grad_mean=avg_grad_mean,
            #           step_max=step_max, step_mean=step_mean
            #     ))
            niter = epoch * len(train_loader) + i
            writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], niter)
            writer.add_scalar('Train/Avg_Loss', losses.avg, niter)
            writer.add_scalar('Train/Avg_Top1', top1.avg / 100.0, niter)
            writer.add_scalar('Train/Avg_Top5', top5.avg / 100.0, niter)


def validate(val_loader, model, criterion, epoch, writer):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # switch to evaluate mode
    model.eval()
    world_size = args.world_size
    rank = args.rank

    with torch.no_grad():
        end = time.time()
        for i, (input, target) in enumerate(val_loader):
            sys.stdout.flush()

            if (epoch + 1) % 10 > 0:
                print('only evaluate the entire dataset for every 10 epochs ')
                break 

            target = target.cuda(async=True)
            input_var = torch.autograd.Variable(input.cuda(), volatile=True)
            target_var = torch.autograd.Variable(target, volatile=True)

            # compute output
            output = model(input_var)
            loss = criterion(output, target_var) / world_size

            # measure accuracy and record loss
            prec1, prec5 = accuracy(output, target, topk=(1, 5))

            reduced_loss = loss.data.clone()
            reduced_prec1 = prec1.clone() / world_size
            reduced_prec5 = prec5.clone() / world_size

            dist.all_reduce_multigpu([reduced_loss])
            dist.all_reduce_multigpu([reduced_prec1])
            dist.all_reduce_multigpu([reduced_prec5])

            losses.update(reduced_loss.item(), input.size(0))
            top1.update(prec1.item(), input.size(0))
            top5.update(prec5.item(), input.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0: # and rank == 0:
                print('Test: [{0}/{1}]\t'
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                      'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                    i, len(val_loader), batch_time=batch_time, loss=losses,
                    top1=top1, top5=top5))
        if rank == 0:
            print(' * Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f}'
                  .format(top1=top1, top5=top5))

            niter = (epoch + 1)
            writer.add_scalar('Eval/Avg_Loss', losses.avg, niter)
            writer.add_scalar('Eval/Avg_Top1', top1.avg / 100.0, niter)
            writer.add_scalar('Eval/Avg_Top5', top5.avg / 100.0, niter)
            sys.stdout.flush() 

    return top1.avg

class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res

def my_log(s, id=0):
    if id == 0:
        logging.info(s)
    else:
        print(s)

if __name__ == '__main__':
    main()
