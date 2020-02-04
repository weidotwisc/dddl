'''Train CIFAR10 with PyTorch.'''
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.backends.cudnn as cudnn

import torchvision
import torchvision.transforms as transforms

import os
import argparse

from models import *
#from utils import progress_bar

import cfg

parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
parser.add_argument('--resume', '-r', action='store_true', help='resume from checkpoint')
## weiz 2019-12-09 starts to add stuff
parser.add_argument('--syncmode', type=int, help='0:single;1:DataParallelTable;2:SYNC;3:dpsgd_adv;4:adpsgd')
parser.add_argument('--epochs', default=200, type=int,help='epochs')
parser.add_argument('--bs', default=128, type=int, help='batch size per gpu')
## weiz 2019-12-09
# weiz 2020-01-09, add differential privacy
parser.add_argument('--algo', default=0, type=int, help='0:baseline, 1-6, per Jie pdf')
parser.add_argument('--stop_clipping', action='store_true', help='turned on when we dont need to clip gradients, but sitll need C to calculate noise by c*sigma')
parser.add_argument('--clipping', '-c', default=0, type=float, help='clipping parameter, if 0 it means no clipping')
parser.add_argument('--sigma', '-s', default=0, type=float, help='sigma')
parser.add_argument('--stats', action='store_true', help='collect min, max, 2-norm of gradients, for each learner')
parser.add_argument('--model',default='resnet',type=str, help='models:vgg|resnet|preactres')
parser.add_argument('--gmin', default=0, type=float, help='gamma min for algo 2')
parser.add_argument('--gmax', default=0, type=float, help='gamma max for algo 2')
parser.add_argument('--b', default=0, type=float, help='the b parameter for algo 2')
parser.add_argument('--js', action='store_true', help='JS denoise')
parser.add_argument('--th', action='store_true', help='TH denoise')
# end of weiz 2020-01-09, add differential privacy
args = parser.parse_args()
print(args)
cfg.init(args.syncmode) # weiz, 2019-12-15, step 1, init cfg

device = 'cuda' if torch.cuda.is_available() else 'cpu'
best_acc = 0  # best test accuracy
start_epoch = 0  # start from epoch 0 or last checkpoint epoch

# Data
print('==> Preparing data..')
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.bs, shuffle=True, num_workers=2)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)

classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')

# Model
net=None
print('==> Building model..')
if(args.model =='vgg'):
    net = VGG('VGG19')
elif(args.model=='resnet'):
    net = ResNet18()
elif(args.model=='preactresnet'):
    net = PreActResNet18()
elif(args.model=='googlenet'):
    net = GoogLeNet()
elif(args.model=='densenet'):
    net = DenseNet121()
elif(args.model=='resnext'):
    net = ResNeXt29_2x64d()
elif(args.model=='mobilenet'):
    net = MobileNet()
elif(args.model=='mobilenetv2'):
    net = MobileNetV2()
elif(args.model=='dpn92'):
    net = DPN92()
elif(args.model=='shufflenetg2'):
    net = ShuffleNetG2()
elif(args.model=='senet18'):
    net = SENet18()
elif(args.model=='shufflenet'):
    net = ShuffleNetV2(1)
elif(args.model=='efficientnetb0'):
    net = EfficientNetB0()
else:
    print('unknown net', args.model)
    sys.exit(-1)
net = net.to(device)
if device == 'cuda':
    if(args.syncmode == cfg.DPT): # weiz 2019-12-15, this is unique for different models
        net = torch.nn.DataParallel(net)
    cudnn.benchmark = True

cfg.flatten_and_bcast(net) # weiz 2019-12-15, step 2, build up the global maps

if args.resume:
    # Load checkpoint.
    print('==> Resuming from checkpoint..')
    assert os.path.isdir('checkpoint'), 'Error: no checkpoint directory found!'
    checkpoint = torch.load('./checkpoint/ckpt.pth')
    net.load_state_dict(checkpoint['net'])
    best_acc = checkpoint['acc']
    start_epoch = checkpoint['epoch']

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)


def adjust_learning_rate(optimizer, epoch):
    if(epoch!=10 and epoch!=15): # the epoch here is realy epoch*num_learners, we assume 16 learners, so the learning rate decays 160 and 240 epoch
        return
    if(epoch == 10):
        args.lr = args.lr / 10;
    elif(epoch == 15):
        args.lr = args.lr / 10;
    for param_group in optimizer.param_groups:
        param_group['lr'] = args.lr

def weiz_gen_laplace(sz, scale):
    #print("sz laplace ", sz)
    m = torch.distributions.laplace.Laplace(torch.tensor(0.0), torch.tensor(scale))
    noise= m.sample(sz)
    noise=noise.cuda()
    return noise
    #print(noise)


# Algorithm 2 Laplace Mechanism w/ clamping
def algo2(model, b, gmin, gmax):
    for param in model.parameters():
        if param.requires_grad:
            #print(param.name, param.size(), param.grad.size(), param.grad.data.size())
            param.grad.data.clamp_(gmin, gmax)
            sz=param.size()
            scale=b*(gmax-gmin)
            noise=weiz_gen_laplace(sz, scale)
            param.grad.data.add_(noise)
            #param.data.add_(noise)

# generate normal distribution, size, mean, sigma
def weiz_gen_normal(sz, mean, sigma):
    m = torch.distributions.normal.Normal(torch.tensor(mean), torch.tensor(sigma))
    noise= m.sample(sz)
    noise=noise.cuda()
    return noise

# gaussian mechanism (clip after averaging)
# @param model: network
# @param s: sigma
# @param c: clipping
def algo4(model, s, c):
    # step 1: gradients clipping
    if(c!=0 and (args.stop_clipping is False)): # stop clipping flag added on 2020-02-02
        nn.utils.clip_grad_norm(model.parameters(), c)
    # step 2: add normal distribution
    for param in model.parameters():
        if param.requires_grad:
            sz=param.size()
            if(c==0):
                sigma=s
            else:
                sigma = s*c
            noise=weiz_gen_normal(sz, float(0), float(sigma))
            param.grad.data.add_(noise)
            
def weiz_perturb_grad(model, algo):
    if(algo==2):
        algo2(model, args.b, args.gmin, args.gmax)
    elif(algo==4):
        algo4(model, args.sigma, args.clipping)
    else:
        print("Algo ", algo, " is  not supported!")
        sys.exit(-1)
        
log_init_flag_grad=False
log_file_name_grad=""
log_file_grad=None

log_init_flag_weights=False
log_file_name_weights=""
log_file_weights=None

def weiz_log_stats_grad(min_val, max_val, norm_val, mean_val):
    global log_file_name_grad
    global log_init_flag_grad
    global log_file_grad
    if(log_init_flag_grad == False):
        log_file_name_grad="./stats/r"+str(cfg.rank)+".g.stats"
        log_file_grad= open(log_file_name_grad, "a")
        log_file_grad.write("%s\t%s\t%s\t%s\n"%("MIN", "MAX", "2-NORM", "MEAN"))
        log_init_flag_grad=True
    log_file_grad.write("%f\t%f\t%f\t%f\n"%(min_val, max_val, norm_val, mean_val))
    log_file_grad.flush()   
    
def weiz_log_stats_weights(min_val, max_val, norm_val, mean_val):
    global log_file_name_weights
    global log_init_flag_weights
    global log_file_weights
    if(log_init_flag_weights == False):
        log_file_name_weights="./stats/r"+str(cfg.rank)+".w.stats"
        log_file_weights = open(log_file_name_weights, "a")
        log_file_grad.write("%s\t%s\t%s\t%s\n"%("MIN", "MAX", "2-NORM", "MEAN"))
        log_init_flag_weights=True
    log_file_weights.write("%f\t%f\t%f\t%f\n"%(min_val, max_val, norm_val, mean_val))
    log_file_weights.flush()   
    
def weiz_stats_grad(net): # note it is model.parameters() that gets passed as argument                                                       
    # min                                                                                                                                    
    parameters=net.parameters()
    min_val =  min(p.grad.data.min() for p in parameters if p.requires_grad)

    # max                                                                                                                                    
    parameters=net.parameters()
    max_val = max(p.grad.data.max() for p in parameters if p.requires_grad)
    
    # mean (i.e. 1-norm)
    parameters=net.parameters()
    total_norm = 0
    norm_type=1
    numel=0
    for p in parameters:
        param_norm = p.grad.data.norm(norm_type)
        total_norm += param_norm.item() ** norm_type
        if(p.requires_grad):
            numel += torch.numel(p)
    total_norm = total_norm ** (1. / norm_type)
    mean_val = total_norm / numel
    
    # 2-norm                                                                                                                                 
    parameters=net.parameters()
    total_norm = 0
    norm_type=2
    for p in parameters:
        param_norm = p.grad.data.norm(norm_type)
        total_norm += param_norm.item() ** norm_type
    total_norm = total_norm ** (1. / norm_type)
    weiz_log_stats_grad(min_val, max_val, total_norm, mean_val)
    

def weiz_stats_weights(net): # note it is model.parameters() that gets passed as argument                                                       
    # min                                                                                                                                    
    parameters=net.parameters()
    min_val =  min(p.data.min() for p in parameters if p.requires_grad)

    # max                                                                                                                                    
    parameters=net.parameters()
    max_val = max(p.data.max() for p in parameters if p.requires_grad)
    
    # mean (i.e. 1-norm)
    parameters=net.parameters()
    total_norm = 0
    norm_type=1
    numel=0
    for p in parameters:
        if(p.requires_grad):
            param_norm = p.data.norm(norm_type)
            total_norm += param_norm.item() ** norm_type
            numel += torch.numel(p)
    total_norm = total_norm ** (1. / norm_type)
    mean_val = total_norm / numel

    # 2-norm                                                                                                                                 
    parameters=net.parameters()
    total_norm = 0
    norm_type=2
    for p in parameters:
        if(p.requires_grad):
            param_norm = p.data.norm(norm_type)
            total_norm += param_norm.item() ** norm_type
    total_norm = total_norm ** (1. / norm_type)
    weiz_log_stats_weights(min_val, max_val, total_norm, mean_val)
    

# return 2-norm of weights
def weiz_weights_norm_2(net):
    parameters=net.parameters()
    total_norm = 0
    norm_type=2
    for p in parameters:
        if(p.requires_grad):
            param_norm = p.data.norm(norm_type)
            total_norm += param_norm.item() ** norm_type
    total_norm = total_norm ** (1. / norm_type)
    return total_norm

def weiz_js_denoise(net, d, sigma, lr, c):
    norm_2 = weiz_weights_norm_2(net)
    scale = (d-2)*sigma*sigma*lr*lr*c*c/(norm_2*norm_2)
    scale = 1-scale
    #if(cfg.rank==0):
        #print("js scale", scale)
    parameters=net.parameters()
    for p in parameters:
        if(p.requires_grad):
            p.data.mul_(scale)
            
            
def weiz_th_denoise(net, d, sigma, lr, c):
    s= torch.sqrt(torch.log(torch.FloatTensor([d]))*2)
    #print("s ", s)
    lambd = sigma*lr*c*s
    print("labmd ", lambd)
    m=torch.nn.Softshrink(lambd.item())
    parameters = net.parameters()
    for p in parameters:
        if(p.requires_grad):
            tmp = m(p.data)
            p.data.copy_(tmp)

# Training
def train(epoch):
    print('\nEpoch: %d' % epoch)
    adjust_learning_rate(optimizer, epoch)
    net.train()
    train_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        cfg.pull_weights(net) # weiz 2019-12-15, pull weights
        # weiz 2020-01-09
        if(args.algo != 0):
            weiz_perturb_grad(net, args.algo)
        if(args.stats):
            weiz_stats_grad(net)
            weiz_stats_weights(net)
        # weiz 2020-01-09
        optimizer.step()
        if(args.js):
            if(args.clipping == 0):
                weiz_js_denoise(net, cfg.net_numel, args.sigma, args.lr, 1)
            else:
                weiz_js_denoise(net, cfg.net_numel, args.sigma, args.lr, args.clipping)
        elif(args.th):
            if(args.clipping == 0):
                weiz_th_denoise(net, cfg.net_numel, args.sigma, args.lr, 1)
            else:
                weiz_th_denoise(net, cfg.net_numel, args.sigma, args.lr, args.clipping)
        else:
            pass
        cfg.push_weights(net) # weiz 2019-12-15, push weights
        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        if(cfg.rank==0 and False):
            print('[%d/%d]Loss: %.3f | Acc: %.3f%% (%d/%d)'
                  % (batch_idx+1, len(trainloader), train_loss/(batch_idx+1), 100.*correct/total, correct, total))

def test(epoch):
    global best_acc
    net.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net(inputs)
            loss = criterion(outputs, targets)

            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            #progress_bar(batch_idx, len(testloader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)'
            #    % (test_loss/(batch_idx+1), 100.*correct/total, correct, total))
            if(cfg.rank == 0):
                print('[%d/%d]Loss: %.3f | Acc: %.3f%% (%d/%d)'
                      % (batch_idx+1, len(testloader), test_loss/(batch_idx+1), 100.*correct/total, correct, total))

    # Save checkpoint.
    acc = 100.*correct/total
    if(cfg.rank == 0):
        print('epoch%d:test_acc:%.3f' % (epoch, acc))
    #if acc > best_acc:
    #    print('Saving..')
    #    state = {
    #        'net': net.state_dict(),
    #        'acc': acc,
    #        'epoch': epoch,
    #    }
    #    if not os.path.isdir('checkpoint'):
    #        os.mkdir('checkpoint')
    #    torch.save(state, './checkpoint/ckpt.pth')
    #    best_acc = acc


for epoch in range(start_epoch, start_epoch+args.epochs):
    train(epoch)
    test(epoch)


cfg.finalize() # step 5, finalize
