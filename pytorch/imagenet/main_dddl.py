import argparse
import os
import random
import shutil
import time
import warnings

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.optim
import torch.multiprocessing as mp
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
# weiz 2020-11-29
import dddl
from dddl_sampler import DddlSampler
model_names = sorted(name for name in models.__dict__
    if name.islower() and not name.startswith("__")
    and callable(models.__dict__[name]))

parser = argparse.ArgumentParser(description='PyTorch ImageNet Training')
parser.add_argument('data', metavar='DIR',
                    help='path to dataset')
parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet18',
                    choices=model_names,
                    help='model architecture: ' +
                        ' | '.join(model_names) +
                        ' (default: resnet18)')
parser.add_argument('-j', '--workers', default=3, type=int, metavar='N',
                    help='number of data loading workers (default: 3)') # weiz 2020-11-29, in dddl, each gpu has 4 (good number on f48) io processes
parser.add_argument('--epochs', default=90, type=int, metavar='N', 
                    help='number of total epochs to run') 
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=32, type=int,
                    metavar='N',
                    help='mini-batch size (default: 32), this is the per GPU '
                         'batch size  when '
                         'using DDDL') # weiz 2020-11-29 in dddl batch size is defined as per  GPU batch size
parser.add_argument('--lr', '--learning-rate', default=0.1, type=float,
                    metavar='LR', help='initial learning rate', dest='lr')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true',
                    help='evaluate model on validation set')
parser.add_argument('--pretrained', dest='pretrained', action='store_true',
                    help='use pre-trained model')
parser.add_argument('--world-size', default=-1, type=int,
                    help='number of nodes for distributed training')
parser.add_argument('--rank', default=-1, type=int,
                    help='node rank for distributed training')
parser.add_argument('--dist-url', default='tcp://224.66.41.62:23456', type=str,
                    help='url used to set up distributed training')

parser.add_argument('--seed', default=None, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=None, type=int,
                    help='GPU id to use.')


parser.add_argument('--accumulation_steps', default=1, type=int, help='accumulation steps')
parser.add_argument('--warmup', default=-1, type=int, help='lr warmup epochs')
parser.add_argument('--syncmode', default='single', type=str, 
                    help='DDP(-2)|DPT(-1)|single(0)|sync(1)|dpsgd(2)|adpsgd(3)|d1d(4)|sync_mpi(5)|sync_grad(6)' ) # weiz 2022-06-03 add sync gradients support
parser.add_argument('--warmup_policy', default='epoch', type=str, help="warmup per epoch or iteration")
best_acc1 = 0


def main():
    # step 1 parse
    args = parser.parse_args()
    # step 2 dddl initializaion weiz 2020-11-29
    rank_seed_mapping = lambda x:x # x is rank, so it is a mapping of rank->seed 
    dddl.init(args.syncmode, rank_seed_mapping)
    if(dddl.rank ==0):
        print(args)
    main_worker(args)
    
    # step 5 DDDL finalize
    dddl.finalize()


def main_worker(args):
    global best_acc1
   

    # create model
    if args.pretrained:
        print("=> using pre-trained model '{}'".format(args.arch))
        model = models.__dict__[args.arch](pretrained=True)
    else:
        print("=> creating model '{}'".format(args.arch))
        model = models.__dict__[args.arch]()

    model = model.cuda() # weiz 2020-11-29
    criterion = nn.CrossEntropyLoss().cuda() # weiz 2020-11-29

    optimizer = torch.optim.SGD(model.parameters(), args.lr,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay)
    cudnn.benchmark = True
    # optionally resume from a checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume) # weiz 2020-11-29, just load checkpoint w/o worrying about which gpu
#             if args.gpu is None:
#                 checkpoint = torch.load(args.resume)
#             else:
#                 # Map model to be loaded to specified single gpu.
#                 loc = 'cuda:{}'.format(args.gpu)
#                 checkpoint = torch.load(args.resume, map_location=loc)
            args.start_epoch = checkpoint['epoch']
            best_acc1 = checkpoint['best_acc1']
            best_acc1 = best_acc1.to(dddl.gpuid) # weiz 2020-12-15, move the checkpoint to the current gpu so that we can compare the two numbers later
#           weiz 2020-11-29, just dont worry about gpu id
#             if args.gpu is not None:
#                 # best_acc1 may be from a checkpoint from a different GPU
#                 best_acc1 = best_acc1.to(args.gpu)
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    # weiz 2020-11-29, bcast model DDDL step3
    dddl.flatten_and_bcast(model)
    # define loss function (criterion) and optimizer
    #criterion = nn.CrossEntropyLoss().cuda(args.gpu)
   


   

    # Data loading code
    traindir = os.path.join(args.data, 'train')
    valdir = os.path.join(args.data, 'val')
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    train_dataset = datasets.ImageFolder(
        traindir,
        transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]))

#    weiz 2020-11-29 
#     if args.distributed:
#         train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
#     else:
#         train_sampler = None

#     train_loader = torch.utils.data.DataLoader(
#         train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
#         num_workers=args.workers, pin_memory=True, sampler=train_sampler)
    train_sampler = DddlSampler(train_dataset)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, 
                                              shuffle=(train_sampler is None), num_workers=args.workers, 
                                              pin_memory=True, sampler= train_sampler)
    
    

    val_loader = torch.utils.data.DataLoader(
        datasets.ImageFolder(valdir, transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    if args.evaluate:
        validate(val_loader, model, criterion, args)
        return

    for epoch in range(args.start_epoch, args.epochs):
#         weiz 2020-11-29
#         if args.distributed:
#             train_sampler.set_epoch(epoch)
        train_sampler.set_epoch(epoch)
        
        if(args.warmup_policy=='epoch'):
            adjust_learning_rate(optimizer, epoch, args)

        # train for one epoch
        train(train_loader, model, criterion, optimizer, epoch, args)

        # evaluate on validation set
        acc1 = validate(val_loader, model, criterion, args)

        # remember best acc@1 and save checkpoint
        is_best = acc1 > best_acc1
        best_acc1 = max(acc1, best_acc1)

#   weiz 2020-11-29 
#         if not args.multiprocessing_distributed or (args.multiprocessing_distributed
#                 and args.rank % ngpus_per_node == 0):
        if dddl.rank == 0:
            save_checkpoint({
                'epoch': epoch + 1,
                'arch': args.arch,
                'state_dict': model.state_dict(),
                'best_acc1': best_acc1,
                'optimizer' : optimizer.state_dict(),
            }, is_best)


def train(train_loader, model, criterion, optimizer, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(
        len(train_loader),
        [batch_time, data_time, losses, top1, top5],
        prefix="Epoch: [{}]".format(epoch))
    data_loader_len=len(train_loader)
    # switch to train mode
    model.train()
    optimizer.zero_grad() # weiz 2020-11-29 zero gradients before training
    end = time.time()
    for i, (images, target) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)

#         if args.gpu is not None:
#             images = images.cuda(args.gpu, non_blocking=True)
#         if torch.cuda.is_available():
#             target = target.cuda(args.gpu, non_blocking=True)

        images = images.cuda() # weiz 2020-11-29
        target = target.cuda() # weiz 2020-11-29

        # compute output
        output = model(images)
        loss = criterion(output, target)
        loss = loss / args.accumulation_steps  # Normalize our loss (if averaged), weiz 2020-11-29
        

        loss.backward()
        if ((i+1)% args.accumulation_steps == 0) or (i+1)==data_loader_len: # weiz 2020-12-08,(i+1) == data_loader_len so when batch size is large, we dont miss any data
            if(i+1 == data_loader_len and dddl.rank == 0):
                print("i:{} data_loader_len:{}".format( i, data_loader_len))
            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), images.size(0))
            top1.update(acc1[0], images.size(0))
            top5.update(acc5[0], images.size(0))
            if(args.warmup_policy=='iteration'):
                adjust_learning_rate_per_iter(optimizer, epoch, args, i, data_loader_len)
            # compute gradient and do SGD step
            dddl.pull_weights(model) # weiz 2020-11-29 DDDL step 4
            optimizer.step()
            optimizer.zero_grad()
            dddl.push_weights(model) # weiz 2020-11-29 DDDL step 4
            
            
        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0 and dddl.rank==0: # weiz 2020-11-29, only rank 0 display
            progress.display(i)


def validate(val_loader, model, criterion, args):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    progress = ProgressMeter(
        len(val_loader),
        [batch_time, losses, top1, top5],
        prefix='Test: ')

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        end = time.time()
        for i, (images, target) in enumerate(val_loader):
#             if args.gpu is not None:
#                 images = images.cuda(args.gpu, non_blocking=True)
#             if torch.cuda.is_available():
#                 target = target.cuda(args.gpu, non_blocking=True)
            images = images.cuda() # weiz 2020-11-29
            target = target.cuda() # weiz 2020-11-29

            # compute output
            output = model(images)
            loss = criterion(output, target)

            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), images.size(0))
            top1.update(acc1[0], images.size(0))
            top5.update(acc5[0], images.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0 and dddl.rank == 0: # weiz 2020-11-29, only rank 0 output stuff
                progress.display(i)

        # TODO: this should also be done with the ProgressMeter
        print(' R{} * Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f}'
              .format(dddl.rank, top1=top1, top5=top5))

    return top1.avg


def save_checkpoint(state, is_best, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, 'model_best.pth.tar')


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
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

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    def __init__(self, num_batches, meters, prefix=""):
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print('\t'.join(entries))

    def _get_batch_fmtstr(self, num_batches):
        num_digits = len(str(num_batches // 1))
        fmt = '{:' + str(num_digits) + 'd}'
        return '[' + fmt + '/' + fmt.format(num_batches) + ']'


def adjust_learning_rate(optimizer, epoch, args):
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
    lr_base = args.lr * (0.1 ** (epoch // 30))
    ratio = args.batch_size * args.accumulation_steps * dddl.Nranks / 256
    if(epoch < args.warmup): # weiz 2020-11-29, learning rate warmup 
        lr = (1 + float((ratio-1))/float(args.warmup)*epoch) * lr_base
    else:
        lr = lr_base * (ratio ) # weiz 2020-11-29, linear scaling
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    print("Epoch: {}, lr_base: {:.6f}, lr: {:.6f}".format(epoch, lr_base, lr))
    
def adjust_learning_rate_per_iter(optimizer, epoch, args, i, data_loader_len):
    """Sets the learning rate to the initial LR decayed by 10 every 30 epochs"""
    lr_base = args.lr * (0.1 ** (epoch // 30))
    ratio = args.batch_size * args.accumulation_steps * dddl.Nranks / 256
    if(epoch < args.warmup): # weiz 2020-11-29, learning rate warmup 
        lr_iter_start = (1 + float((ratio-1))/float(args.warmup)*epoch) * lr_base
        lr_iter_end = (1 + float((ratio-1))/float(args.warmup)*(epoch+1)) * lr_base
        lr = lr_iter_start + (lr_iter_end - lr_iter_start)/data_loader_len*i
    else:
        lr = lr_base * (ratio ) # weiz 2020-11-29, linear scaling
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    print("Epoch: {}, lr_base: {:.6f}, lr: {:.6f}".format(epoch, lr_base, lr))


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


if __name__ == '__main__':
    main()
