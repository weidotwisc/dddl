from PIL import Image

import pyblc                                                                    # ULI
import os
import torch
import math
pyblc.sncInitMPI("dummystring")
rank = pyblc.sncQRank()
Nranks = pyblc.sncQNranks()
if "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
    locrank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
    print("Setting device to "+str(locrank))
    gpuid = locrank
    # print("setting cuda visible devices to "+str(gpuid))
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(gpuid)
    torch.cuda.set_device(gpuid)
    print("torch device set to: "+str(torch.cuda.current_device()))
else:
    gpuid = 0

import sys
import time
import numpy as np

import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim
import resnet

num_classes=1000 # 21841 
print_debug_weights=0

################################################################################
# Maps value between 0 and 1 to RGB spectrum. 
# 0 is 'blue', 0.5 is green, 1 is yellow.
################################################################################
def FloatToRGBSpectrum(F):                                                      # input is 0.0 to 1.0
    if F<0.000001:
        R=0
        G=0
        B=0
    elif F<0.5:
        R = 0
        G = int(round(F*2*255))
        B = 255-int(round((F)*2*255))
    else:
        R = int(round((F-0.5)*2*255))
        G = 255
        B = 0

    return R,G,B

################################################################################
# From torchvision script. higher acc values than direct computation.
################################################################################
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


################################################################################
def scale_parms(model,factor):
    # for name, param in model.state_dict().items():
    for param in model.parameters():
        if param.requires_grad:
            param.data.mul_(factor)



################################################################################
def bld_descr(model):
    L = []
    sz = 0
    print(">>>>>>>>>>>>>>>>>>>>")
    # for name, param in model.state_dict().items():
    for param in model.parameters():
        #print("  ~ "+name)
        if param.requires_grad:
            L.append(param.element_size()*torch.numel(param))
            L.append(param.data_ptr())
            sz += param.element_size()*torch.numel(param)                  # should work for fp16 and fp32 (half)
    L = np.asarray(L,dtype=np.uint64)
    # print(type(L))
    print(L)
    print("<<<<<<<<<<<<<<<<<<<<<")
    return L,sz
                     
################################################################################
def create_model():
    model = resnet.resnet50(pretrained=False)
    model.cuda()
    return model

################################################################################
def CreateLoader(augmode,nthr,batchsize,datapath,rank,Nranks):
    bcap=10
    wdth=224
    hght=224
    lblsz=num_classes

    loader = pyblc.ldrInit(bcap,datapath,augmode,wdth,
                           hght,lblsz,nthr,batchsize,
                           rank,Nranks)   
    return loader

################################################################################    
def adjust_learning_rate(optimizer, lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


################################################################################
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


################################################################################
def SaveChkpt(state,iteration,chkptpath):
    filename=chkptpath+"chkpt"+str(iteration)+".tar"
    torch.save(state,filename)

################################################################################
def trainloop(model,optimizer,start_iter,chkpt_save_path, data_path, num_iters, batch_size, lr_sched_parm, 
          init_lr, sync_mode, chkpt_iter):

    criterion = nn.CrossEntropyLoss().cuda()
    cudnn.benchmark = True   # enable cudnn self-tuning

    model.train()

    if sync_mode==1 or sync_mode==2 or sync_mode==4:
        wdscr,bsize = bld_descr(model)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdl = pyblc.sncPrepareCudaHostBuffer(bsize)
        print("prepared host buffer")
        pyblc.sncBroadcastmulti(wdscr,bhdl,1.0)
    elif sync_mode==6 or sync_mode ==7 or sync_mode==8:
        wdscr,bsize = bld_descr(model)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
        print("prepared dev buffer")
        pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
    elif sync_mode==3 or sync_mode==5:
        import pyddl
        if "DDL_OPTIONS" in os.environ:
            ddl_opts = os.environ["DDL_OPTIONS"]
            pyddl.ddl_init(ddl_opts)
        else:
            print("ERROR: Mode 3 requires DDL_OPTIONS to be set!\n")
            exit()
        wdscr,bsize = bld_descr(model)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
        print("prepared dev buffer")
        pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
    elif sync_mode==21: # allreduce via nccl2
        wdscr,bsize = bld_descr(model)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
        pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
    elif sync_mode==22: # allreduce via nccl2
        wdscr,bsize = bld_descr(model)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdld_lastround = pyblc.sncPrepareCudaDevBuffer(bsize)
        pyblc.sncBroadcastmulti(wdscr,bhdld_lastround,1.0)

    rhdl = 0
    train_loader = CreateLoader(0x13,10,batch_size,data_path,rank,Nranks)
    num_total_imgs=1281000
    if(sync_mode == 8): # added 2019-02-01 bring up the logistics for sync_mode 8 here, simplied code
        minibatch_per_epoch = math.ceil((float(num_total_imgs)/float(batch_size))) 
        total_epochs = math.ceil(float(batch_size*Nranks*num_iters)/float(num_total_imgs))
        pyblc.p2p_asyncSetMinibatchPerEpoch(minibatch_per_epoch)
        pyblc.p2p_asyncSetTotalEpochs(total_epochs)
    lr = init_lr
    rep_interv=100
    tstart = time.time()
    finished = 0 # added 2019-01-19, Wei
    _global_iter=0
    _last_print_cnt=0
    _last_chkpt_cnt=0
    processed_batches=0
    while(0 == finished):
        for itr in range(start_iter,num_iters):                                           # go through iterations
            if(sync_mode == 8):
                _global_iter = pyblc.p2p_asyncGetMBs()/Nranks; # global_iter records how many super-batches globally have processed
                lr = init_lr*pow(0.1,int(_global_iter/lr_sched_parm))
            else:
                lr = init_lr*pow(0.1,int(itr/lr_sched_parm))
            adjust_learning_rate(optimizer,lr)

            Ls,Is = pyblc.ldrNextbatch(train_loader)
            Is = np.transpose(Is,[0,3,1,2])
            input = torch.from_numpy(Is)                                         # is NWHC, needs NCWH
            Ls = np.argmax(Ls, axis=1)
            target = torch.from_numpy(Ls)

            target = target.cuda(async=True)
            input_var = torch.autograd.Variable(input).cuda()                    # needs .cuda if model not dataparallel
            target_var = torch.autograd.Variable(target).cuda()                  # needs .cuda if model not dataparallel
        
            debug_print_weights(model,"start of iteration")
            output = model(input_var)                                            # compute output
            debug_print_weights(model,"after forward")
            loss = criterion(output, target_var)
            optimizer.zero_grad()
            loss.backward()                                                      # computes gradients 
        
            debug_print_weights(model,"after backward")

            if sync_mode==2 and rhdl!=0:
                pyblc.sncWaitreducemulti(rhdl)                                   # make sure background comp finished 
                pyblc.sncRetrievereducemulti(wdscr,bhdl,1.0/Nranks)
                rhdl=0
            if sync_mode==5 and rhdl!=0:
                pyddl.ddl_retrievereduce(rhdl)
                pyblc.sncDistribFloatBuffers(wdscr,bhdld,1.0/Nranks)             # spread host buf to dev bufs and scale
            if sync_mode==7:
                pyblc.p2p_syncAdvPullWeights(wdscr,bhdld)
            if sync_mode==8:
                pyblc.p2p_asyncPullWeights(wdscr,bhdld)
            if sync_mode==22: # added 2019-10-13 , simulating async weights via ddl for now, just use a buffer 
                pyblc.sncN2Allreduce(bhdld_lastround,int(bsize/4),0)
                pyblc.sncDistribBuffers(wdscr,bhdld_lastround)
                scale_parms(model,1.0/Nranks)
                

            debug_print_weights(model,"before step")
            optimizer.step()                                 
            processed_batches = processed_batches+1                 
            debug_print_weights(model,"after step")
        
            if sync_mode==1:
                pyblc.sncAllreducemulti(wdscr,bhdl,1.0/Nranks)
            elif sync_mode==2:
                rhdl = pyblc.sncSubmitreducemulti(wdscr,bhdl,1.0)
            elif sync_mode==3:
                pyblc.sncGatherFloatBuffers(wdscr,bhdld)
                rv = pyddl.ddl_allreduce_sum(bhdld,int(bsize/4))
                if rv != 0:
                    print(" PyDDL return code not 0! "+str(rv))
                pyblc.sncDistribFloatBuffers(wdscr,bhdld,1.0/Nranks)
            elif sync_mode==4:
                rhdl = pyblc.sncSubmitreducemulti(wdscr,bhdl,1.0)
                pyblc.sncWaitreducemulti(rhdl)                                      # make sure background comp finished 
                pyblc.sncRetrievereducemulti(wdscr,bhdl,1.0/Nranks)
            elif sync_mode==5:
                pyblc.sncGatherFloatBuffers(wdscr,bhdld)  
                rhdl = pyddl.ddl_submitreduce(bhdld,bsize/4)
            elif sync_mode==6:
                pyblc.sncGatherBuffers(wdscr,bhdld)
                pyblc.sncN2Allreduce(bhdld,bsize/4,0)
                pyblc.sncDistribBuffers(wdscr,bhdld)
                scale_parms(model,1.0/Nranks)
            elif sync_mode==7:
                pyblc.p2p_syncAdvPushWeights(wdscr, bhdld)
            elif sync_mode==8:
                pyblc.p2p_asyncPushWeights(wdscr, bhdld)
            elif sync_mode==21: # added 2019-10-13
                pull_timer_start = time.perf_counter()
                pyblc.sncGatherBuffers(wdscr,bhdld)
                pyblc.sncN2Allreduce(bhdld,int(bsize/4),0)
                pyblc.sncDistribBuffers(wdscr,bhdld)
                scale_parms(model,1.0/Nranks)
                pull_timer_end = time.perf_counter()
            elif sync_mode==22: # added 2019-02-24, simulation of async weights via nccl
                pyblc.sncGatherBuffers(wdscr,bhdld_lastround)

            debug_print_weights(model,"after sync")

            if(sync_mode == 8): # 2019-01-19, syncmode 8 loss acc logging
                if((rank == 0) and (int(_global_iter/rep_interv) > int(_last_print_cnt))):
                    _last_print_cnt = int(_global_iter/rep_interv)
                    tend = time.time()
                    tdiff = tend-tstart
                    prec1, prec5 = accuracy(output.data, target, topk=(1, 5))
                    print('rank={0} itr={1} lr={plr:.5f} loss={pls:.3f} pr1={pr1:.3f} pr5={pr5:.3f} time={tm:.4f}'.format(
                        rank,_last_print_cnt*rep_interv,plr=lr,pls=loss.data.item(),pr1=prec1.item(),pr5=prec5.item(),tm=tdiff))

                    # print("rank="+str(rank)+" itr="+str(itr)+" lr="+str(lr)
                    #       +" loss="+str(loss.data[0])+" pr1="+str(prec1[0])+" pr5="+str(prec5[0])
                    #       +" time="+str(tdiff))
                    tstart = time.time()
                if( rank==0 and (int(_global_iter/chkpt_iter)> int(_last_chkpt_cnt))):
                    _last_chkpt_cnt = int(_global_iter/chkpt_iter)
                    print("Saving checkpoint at iteration "+str(_last_chkpt_cnt*chkpt_iter))
                    SaveChkpt({
                        'iteration': _last_chkpt_cnt*chkpt_iter,
                        'arch': "resnet50",
                        'state_dict': model.state_dict(),
                        'optimizer' : optimizer.state_dict(),
                    },_last_chkpt_cnt*chkpt_iter,chkpt_save_path);
            else:
                if itr%rep_interv==0:
                    tend = time.time()
                    tdiff = tend-tstart
                    prec1, prec5 = accuracy(output.data, target, topk=(1, 5))
                    print('rank={0} itr={1} lr={plr:.5f} loss={pls:.3f} pr1={pr1:.3f} pr5={pr5:.3f} time={tm:.4f}'.format(
                        rank,itr,plr=lr,pls=loss.data.item(),pr1=prec1.item(),pr5=prec5.item(),tm=tdiff))

                    # print("rank="+str(rank)+" itr="+str(itr)+" lr="+str(lr)
                    #       +" loss="+str(loss.data[0])+" pr1="+str(prec1[0])+" pr5="+str(prec5[0])
                    #       +" time="+str(tdiff))
                    tstart = time.time()
                
                if rank==0 and itr%chkpt_iter==0:
                    print("Saving checkpoint at iteration "+str(itr))
                    SaveChkpt({
                        'iteration': itr,
                        'arch': "resnet18",
                        'state_dict': model.state_dict(),
                        'optimizer' : optimizer.state_dict(),
                    },itr,chkpt_save_path);
            
            # WEI asyncp2p checking loop termination condition
            if(sync_mode == 8):
                _epoch = pyblc.p2p_asyncGetEpoch()
                if(_epoch > total_epochs):
                    finished = 1
                    break
            # end of asyncp2p checking loop termination
         #enf of for (iter = start_iter .. iter_number)
        if(sync_mode != 8):
             finished = 1
    # end of while(0 == finished)
    if sync_mode==2 and rhdl==0 and itr!=start_iter:
        print("ERROR in retrieval!, no rhdl")
    if sync_mode==2 and rhdl!=0:
        pyblc.sncWaitreducemulti(rhdl)                                   # make sure background comp finished 
        pyblc.sncRetrievereducemulti(wdscr,bhdl,1.0/Nranks)
        rhdl=0
    if sync_mode==5 and rhdl!=0: 
        pyddl.ddl_retrievereduce(rhdl)
        pyblc.sncDistribFloatBuffers(wdscr,bhdld,1.0/Nranks) 
    if sync_mode ==8:
        pyblc.sncAllreducemulti(wdscr,bhdld,1.0/Nranks) # added by Wei 2018-10-05, for decentralized one we average weights in the end
    print("rank ", rank, " processed ", processed_batches)
    pyblc.ldrFinalize(train_loader);
    return

################################################################################
def debug_print_weights(model,messg):
    if print_debug_weights==1:
        print(" !!! DEBUG !!!  "+messg)
        pyblc.sncBarrier()
        print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        print(model.state_dict())
        print("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        pyblc.sncBarrier()


################################################################################
def train(chkpt_save_path, data_path, num_iters, batch_size, lr_sched_parm, 
          init_lr, sync_mode, chkpt_iter):
    print("RUNNING train\n chkpt_save_path="+str(chkpt_save_path)
          +"\n data_path="+str(data_path)+"\n num_iters="
          +str(num_iters)+"\n batch_size="+str(batch_size)+"\n lr_sched_parm="
          +str(lr_sched_parm)+"\n init_lr="+str(init_lr)+"\n sync_mode="
          +str(sync_mode)+"\n chkpt_iter"+str(chkpt_iter))

    model = create_model()
    optimizer = torch.optim.SGD(model.parameters(), init_lr,
                                momentum=0.9,weight_decay=0.0001)
        
    trainloop(model,optimizer,0,chkpt_save_path, data_path, num_iters, batch_size, lr_sched_parm, 
          init_lr, sync_mode, chkpt_iter)

    if rank==0:
        SaveChkpt({
            'iteration': num_iters,
            'arch': "resnet18",
            'state_dict': model.state_dict(),
            'optimizer' : optimizer.state_dict(),
        },num_iters,chkpt_save_path);
        print(" Training finished, final checkpoint saved at iteration "+str(num_iters))
    debug_print_weights(model," after training")
    evalloop(model,data_path,batch_size,int(50000/batch_size))   # each rank evals to get a number before saving
    return


################################################################################
def restart(chkpt_load_path, restart_iter, chkpt_save_path, data_path, 
            num_of_iters, batch_size, lr_sched_parm, init_lr, 
            sync_mode, checkptiter):
    print("RUNNING restart\n chkpt-load-path="+str(chkpt_load_path)
          +"\n restart_iter="+str(restart_iter)+"\n chkpt-save-path="
          +str(chkpt_save_path)+"\n data-path="+str(data_path)
          +"\n num-of-iters="+str(num_of_iters)+"\n batch-size="+str(batch_size)
          +"\n lr_sched-param="+str(lr_sched_parm)+"\n init_lr="+str(init_lr)
          +"\n sync_mode="+str(sync_mode)+"\n checkptiter="+str(checkptiter) )

    model = create_model()
    if os.path.isfile(chkpt_load_path):
        print("=> loading checkpoint '{}'".format(chkpt_load_path))
        checkpoint = torch.load(chkpt_load_path)
        model.load_state_dict(checkpoint['state_dict'])
        print("=> loaded checkpoint '{}'".format(chkpt_load_path))
    else:
        print("=> no checkpoint found at '{}'".format(chkpt_load_path))
        exit()

    optimizer = torch.optim.SGD(model.parameters(), init_lr,
                                momentum=0.9,weight_decay=0.0001)
        
    trainloop(model,optimizer,restart_iter,chkpt_save_path, data_path, num_of_iters, batch_size, lr_sched_parm, 
              init_lr, sync_mode, checkptiter)

    if rank==0:
        SaveChkpt({
            'iteration': num_of_iters,
            'arch': "resnet18",
            'state_dict': model.state_dict(),
            'optimizer' : optimizer.state_dict(),
        },num_of_iters,chkpt_save_path);
        print(" Training finished, final checkpoint saved at iteration "+str(num_of_iters))
    debug_print_weights(model," after restart")
    evalloop(model,data_path,batch_size,50000/batch_size)   # each rank evals to get a number before saving

    return


################################################################################
def NumCorrect(output,target):
    _, pred = output.data.topk(1, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    nc = torch.sum(correct)
    # print(nc)
    return nc

################################################################################
def evalloop(model,data_path,batch_size,num_iters):
    model.eval()
    loader = CreateLoader(0x30,20,batch_size,data_path,rank,Nranks)             # no mirror or random crop

    top1 = AverageMeter()
    top5 = AverageMeter()

    NC=0.0
    NT=0.0
    rep_interv=100
    tstart = time.time()
    for itr in range(1,num_iters):                                           # go through iterations
        Ls,Is = pyblc.ldrNextbatch(loader)
        Is = np.transpose(Is,[0,3,1,2])
        input = torch.from_numpy(Is)                                         # is NWHC, needs NCWH
        Ls = np.argmax(Ls, axis=1)
        target = torch.from_numpy(Ls)

        target = target.cuda(async=True)
        input_var = torch.autograd.Variable(input).cuda()                    # needs .cuda if model not dataparallel

        output = model(input_var)                                            # compute output

        ncorr = NumCorrect(output,target)
        NC += ncorr
        NT += target.numel()
        if itr%10==0:
            print("Iteration "+str(itr))

        prec1, prec5 = accuracy(output.data, target, topk=(1, 5))
        top1.update(prec1[0], input.size(0))
        top5.update(prec5[0], input.size(0))


    print("Top 1 accuracy: {0:.3f}/{1:.3f}={2:.3f}".format(NC,NT,(NC/NT)))
    print(' * Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f}'.format(top1=top1, top5=top5))
    pyblc.ldrFinalize(loader)
    return

################################################################################
def eval( chkpt_load_path, data_path, batch_size, num_iters):
    print("RUNNING eval\n chkpt-load-path="+str(chkpt_load_path)
          +"\n data-path="+str(data_path)
          +"\n batch-size="+str(batch_size)+"\n num-of-iters="+str(num_iters))

    model = create_model()
    if os.path.isfile(chkpt_load_path):
        print("=> loading checkpoint '{}'".format(chkpt_load_path))
        checkpoint = torch.load(chkpt_load_path)
        model.load_state_dict(checkpoint['state_dict'])
        print("=> loaded checkpoint '{}'".format(chkpt_load_path))
    else:
        print("=> no checkpoint found at '{}'".format(chkpt_load_path))
        exit()
    cudnn.benchmark = True   # enable cudnn self-tuning


    debug_print_weights(model," after loading model for eval")
    evalloop(model,data_path, batch_size, num_iters)

    return

################################################################################
def TableauTensorToImage(Tnsr,TnsrRef, label):
    print(">>>>>>>>>>>>>>>>>>>> "+label+" >>>>>>>>>>>>>>>>>>>>>>>>>")
    #print(Tnsr)
    print(TnsrRef)
    #print("<<<<<<<<<<<<<<<<<<<< "+label+" <<<<<<<<<<<<<<<<<<<<<<<<<")
    Q = np.zeros((num_classes,num_classes,3),dtype=np.float32)
    for i in range(0,num_classes):
        for j in range (0,num_classes):
            Red,Green,Blue = FloatToRGBSpectrum(np.minimum(1.0,Tnsr[i][j]/TnsrRef))  # max is each pixel 1.0
            Q[i][j][0] = Red
            Q[i][j][1] = Green
            Q[i][j][2] = Blue

    rescaled = Q.astype(np.uint8)
    #print(">>>>>>>>>>>>>>>>>>>>> "+label+" as RGB >>>>>>>>>>>>>>>>>")
    #print(rescaled)
    #print("<<<<<<<<<<<<<<<<<<<<< "+label+" as RGB <<<<<<<<<<<<<<<<<")
    img = Image.fromarray(rescaled,'RGB')
    img.save('Tableau/P_'+label+' '+str(TnsrRef)+'.png')
    return

################################################################################
def robustness( adv_steps, adv_factor, chkpt_load_path, data_path, num_images):
    print("RUNNING robustness\n adv_steps="+str(adv_steps)+"\n adv_factor="
          +str(adv_factor)+"\n chkpt-load-path="+str(chkpt_load_path)
          +"\n data-path="+str(data_path)+"\n num-images="+str(num_images))

    model = create_model()                                                      # recreate network
    if os.path.isfile(chkpt_load_path):
        print("=> loading checkpoint '{}'".format(chkpt_load_path))
        checkpoint = torch.load(chkpt_load_path)
        model.load_state_dict(checkpoint['state_dict'])                         # load parameters
        print("=> loaded checkpoint '{}'".format(chkpt_load_path))
    else:
        print("=> no checkpoint found at '{}'".format(args.resume))
        exit()
    cudnn.benchmark = True   # enable cudnn self-tuning
    model.eval()
    criterion = nn.CrossEntropyLoss().cuda()

    loader = CreateLoader(0x30,1,1,data_path,rank,Nranks)                       # no mirror or random crop, 1 image at a time, fixed order from file

    M = np.zeros((num_classes,num_classes),dtype=np.float32)                    # accumul steps for transitions
    C = np.zeros((num_classes,num_classes),dtype=np.float32)                    # counting number of testcases for a transition
    C = C+0.0000001
    L2 = np.zeros((num_classes,num_classes),dtype=np.float32)                   # accumulate norms for transitions
    L1 = np.zeros((num_classes,num_classes),dtype=np.float32)
    Li = np.zeros((num_classes,num_classes),dtype=np.float32)
    correct = 0
    total = 0
    scnt = 0
    for itr in range(0,num_images/Nranks):                                      # process target number of images
        Ls,Is = pyblc.ldrNextbatch(loader)
        Is = np.transpose(Is,[0,3,1,2])
        input = torch.from_numpy(Is)                                            # is NWHC, needs NCWH
        Ls = np.argmax(Ls, axis=1)
        target = torch.from_numpy(Ls)

        cinput = input.clone()                                                  # make copy of input
        target = target.cuda(async=True)
        input_var = torch.autograd.Variable(input, requires_grad=True).cuda()   # needs .cuda if model not dataparallel
        output = model(input_var)                                               # compute output
        ncorr = NumCorrect(output,target)
        correct += ncorr
        total += cinput.numel()
        if ncorr==1:                                                            # if image classified correctly, do robustness
            org = target.data.item()
            print("COMP: "+str(org))
            dosave=0
            for emod in range(0,num_classes):                                   # try all the variants
                if (emod==org):
                    continue                                                    # transform to self ignored
                # print("  TGT: "+str(emod))
                target.data[0] =emod                                            # overwrite content of target with new one
                input = cinput.clone()
                input = input.cuda()
                input = torch.autograd.Variable(input, 
                                                requires_grad=True)   
                for j in range(0,adv_steps):
                    output = model(input)                                       # compute output
                    pred = output.data.max(1, keepdim=True)[1]                  # get the index of the max log-probability
                    # print("   step "+str(j)+" pred "+str(pred[0][0]))
                    if pred[0][0]==emod:
                        break;
                    loss = criterion(output,target)
                    loss.backward()
                    input.data -= adv_factor*input.grad.data
                    input.data = torch.clamp(input.data,min=-0.43,max=2.81)

                M[org,emod] += j
                C[org,emod] += 1

                Porg = cinput.cpu().numpy()
                P = input.data.cpu().numpy()
                D = P-Porg
                L2[org,emod] += np.linalg.norm(D)
                L1[org,emod] += np.linalg.norm(np.reshape(D,(3*224*224)),1)
                Li[org,emod] += np.linalg.norm(np.reshape(D,(3*224*224)),np.inf)
                print("== rnk {} org {}  tgt {}  stps {}".format(rank,org,emod,j))

                if scnt<1000:
                    print("Saving image %d" %(scnt))
                    P = np.transpose(P,[0,2,3,1])
                    MI = np.reshape(P,(224,224,3))
                    rescaled = (255.0 * (MI+0.5)/1.1).astype(np.uint8)
                    img = Image.fromarray(rescaled,'RGB')
                    img.save('Tableau/'+str(org)+"to"+str(emod)+"s"+str(j)+"_"+str(rank)+"."+str(itr)+'_MI.png')
                        
                    D = np.transpose(D,[0,2,3,1])
                    DI = np.reshape(D,(224,224,3))
                    rescaled = (np.minimum(255.0,np.absolute(2550.0 * (DI)/1.1))).astype(np.uint8)
                    img = Image.fromarray(rescaled,'RGB')
                    img.save('Tableau/'+str(org)+"to"+str(emod)+"s"+str(j)+"_"+str(rank)+"."+str(itr)+'_SD.png')

                    DI = np.reshape(D,(224,224,3))
                    rescaled = (np.minimum(255.0,np.absolute(255.0 * (DI)/1.1))).astype(np.uint8)
                    img = Image.fromarray(rescaled,'RGB')
                    img.save('Tableau/'+str(org)+"to"+str(emod)+"s"+str(j)+"_"+str(rank)+"."+str(itr)+'_DI.png')
                    dosave=1
                    scnt += 1;
            if dosave==1:
                Pt = np.transpose(Porg,[0,2,3,1])
                OI = np.reshape(Pt,(224,224,3))
                rescaled = (255.0  * ((OI+0.5)/1.1)).astype(np.uint8)      # compresses color a bit, only for viz
                img = Image.fromarray(rescaled,'RGB')
                img.save('Tableau/'+str(org)+"_"+str(rank)+"."+str(itr)+'_OI.png')

        else:  # did not classify correctly
            print("SKIP: ")

    print("================ Processing finished ===============")
                

    blc_buf_length = M.size+128
    blc_buf_handle = pyblc.sncPrepareCudaHostBuffer(blc_buf_length*4)
    pyblc.sncWriteNPArrayToBuffer(M,blc_buf_handle,0,M.size)
    pyblc.sncAllreduce(blc_buf_handle,blc_buf_length)
    pyblc.sncReadNPArrayFromBuffer(M,blc_buf_handle,0,M.size)
    pyblc.sncWriteNPArrayToBuffer(C,blc_buf_handle,0,C.size)
    pyblc.sncAllreduce(blc_buf_handle,blc_buf_length)
    pyblc.sncReadNPArrayFromBuffer(C,blc_buf_handle,0,C.size)
    pyblc.sncWriteNPArrayToBuffer(L1,blc_buf_handle,0,C.size)
    pyblc.sncAllreduce(blc_buf_handle,blc_buf_length)
    pyblc.sncReadNPArrayFromBuffer(L1,blc_buf_handle,0,C.size)
    pyblc.sncWriteNPArrayToBuffer(L2,blc_buf_handle,0,C.size)
    pyblc.sncAllreduce(blc_buf_handle,blc_buf_length)
    pyblc.sncReadNPArrayFromBuffer(L2,blc_buf_handle,0,C.size)
    pyblc.sncWriteNPArrayToBuffer(Li,blc_buf_handle,0,C.size)
    pyblc.sncAllreduce(blc_buf_handle,blc_buf_length)
    pyblc.sncReadNPArrayFromBuffer(Li,blc_buf_handle,0,C.size)
    R = M/C
    if rank==0:
        np.set_printoptions(threshold=np.nan)
        # print(">>>>>>>>>>>>>>>>>>>>> R >>>>>>>>>>>>>>>>>>>>>>>>>")
        # print(R)
        # print("<<<<<<<<<<<<<<<<<<<<< R <<<<<<<<<<<<<<<<<<<<<<<<<")
        # print(">>>>>>>>>>>>>>>>>>>>> M >>>>>>>>>>>>>>>>>>>>>>>>>")
        # print(M)
        # print("<<<<<<<<<<<<<<<<<<<<< M <<<<<<<<<<<<<<<<<<<<<<<<<")
        # print(">>>>>>>>>>>>>>>>>>>>> C >>>>>>>>>>>>>>>>>>>>>>>>>")
        # print(C)
        # print("<<<<<<<<<<<<<<<<<<<<< C <<<<<<<<<<<<<<<<<<<<<<<<<")

        Rmax = np.max(R)
        TableauTensorToImage(R,Rmax,"Steps_max")

        hist,edgs = np.histogram(R[R!=0],bins=30)
        print(edgs)
        print(hist)

        Rmean = np.sum(R)/np.count_nonzero(R)
        TableauTensorToImage(R,Rmean,"Steps_mean")

        L1 = L1/C          # average L1 norm per image'
        L1max = np.max(L1)
        TableauTensorToImage(L1,L1max,"L1_max")

        hist,edgs = np.histogram(L1[L1!=0],bins=30)
        print(edgs)
        print(hist)

        L2 = L2/C
        L2max = np.max(L2)
        TableauTensorToImage(L2,L2max,"L2_max")

        hist,edgs = np.histogram(L2[L2!=0],bins=30)
        print(edgs)
        print(hist)

        Li = Li/C
        Limax = np.max(Li)
        TableauTensorToImage(Li,Limax,"Li_max")

        hist,edgs = np.histogram(Li[Li!=0],bins=30)
        print(edgs)
        print(hist)

        L1 = L1/C          # average L1 norm per image'
        L1mean = np.sum(L1)/np.count_nonzero(L1)
        TableauTensorToImage(L1,L1mean,"L1_mean")

        L2 = L2/C
        L2mean = np.sum(L2)/np.count_nonzero(L2)
        TableauTensorToImage(L2,L2mean,"L2_mean")

        Li = Li/C
        Limean = np.sum(Li)/np.count_nonzero(Li)
        TableauTensorToImage(Li,Limean,"Li_mean")

    print("============== robustness completed ====================")
    pyblc.ldrFinalize(loader)
    return



################################################################################
def adversarial(adv_steps, adv_fraction, adv_factor, chkpt_save_path, 
                data_path, num_of_iters, 
                batch_size, lr_sched_param, init_lr, sync_mode, chkptiter):
    print("RUNNING adversarial\n adv_steps="+str(adv_steps)+"\n adv_fraction="
          +str(adv_fraction)+"\n adv_factor="+str(adv_factor)
          +"\n chkpt-save-path="+str(chkpt_save_path)+"\n data-path="
          +str(data_path)+"\n num-of-iters="+str(num_of_iters)
          +"\n batch-size="+str(batch_size)+"\n lr_sched-param="
          +str(lr_sched_param)+"\n init_lr="+str(init_lr)+"\n sync_mode="
          +str(sync_mode)+"c\n hkptiter="+str(chkptiter))
    return




################################################################################
def print_Usage():
        print("Usage: first argument determines the mode")
        print("train <chkpt-save-path> <data-path> <num-of-iters> <batch-size> <lr_sched-param> <init_lr> <syncmode> <chkptiter>")
        print("restart <chkpt-load-path> <restart_iter> <chkpt-save-path> <data-path> <num-of-iters> <batch-size> <lr_sched-param> <init_lr> <syncmode> <checkptiter>")
        print("eval <chkpt-load-path> <data-path> <batch-size> <num-of-iters>, This will for now run single GPU!")
        print("robustness <adv_steps> <adv_factor> <chkpt-load-path> <data-path> <num-images>")
        print("adversarial <adv_steps> <warmup_iters> <adv_factor> <chkpt-save-path> <data-path> <num-of-iters> <batch-size> <lr_sched-param> <init_lr> <syncmode> <chkptiter>")
        print("-- Legend --")
        print(" <chkpt-save-path> : eg /home/user/directory/prefix, do not end with '/'")
        print(" <data-path>       : path to file with lists of image files and labels")
        print(" <num-of-iters>    : how many iterations training runs")
        print(" <batch-size>      : the batch size for a rank. effective batch is #ranks*batch_size")
        print(" <lr_sched_param>  : every lr-sched-parm iterations lr=lr*01")
        print(" <init_lr>         : Initial learning rate for formula")
        print(" <chkpt-load-path> : Where to load weights from, e.g. graph-load-path + '-number'")
        print(" <restart_iter>    : Which iteration number to use on restart. Has to match existing checkpoint")
        print(" <syncmode>        : 0: none, 1: pyblcallreduce")
        print(" <chkptiter>       : checkpoint written when iter%chkptiter==0")
        print(" <model-write-path>: path to non-existing directory. Dir will be created and model placed there.")
        print(" <adv_steps>       : how many steps can the atempt to find adversarial make")
        print(" <adv_fraction>    : fraction of correctly classified images made adversarials")
        print(" <adv_factor>      : factor by which gradient it multiplied in descent")





################################################################################
# Args: Path were to save checkpoints and path where to load data from 
################################################################################
if __name__ == '__main__':
    if len(sys.argv)<2:
        print_Usage()
        exit()

    if sys.argv[1]=="train":
        if len(sys.argv)!=10:
            print("!!!  Incorrect number of args for train.")
            print_Usage()
        else:
            train(sys.argv[2],                                                  # chkpt-save-path
                  sys.argv[3],                                                  # data-path
                  int(sys.argv[4]),                                             # num iters
                  int(sys.argv[5]),                                             # batch size
                  float(sys.argv[6]),                                           # lr-param
                  float(sys.argv[7]),                                           # init-lr
                  int(sys.argv[8]),                                             # syncmode
                  int(sys.argv[9]))                                             # chkptiter
    elif sys.argv[1]=="adversarial":
        if len(sys.argv)!=13:
            print("!!!  Incorrect number of args for adversarial.")
            print_Usage()
        else:
            adversarial(int(sys.argv[2]),                                       # adv_steps
                        float(sys.argv[3]),                                     # adv_fraction
                        float(sys.argv[4]),                                     # adv_factor
                        sys.argv[5],                                            # chkpt-save-path
                        sys.argv[6],                                            # data-path
                        int(sys.argv[7]),                                       # num iters
                        int(sys.argv[8]),                                       # batch size
                        float(sys.argv[9]),                                     # lr-param
                        float(sys.argv[10]),                                    # init-lr
                        int(sys.argv[11]),                                      # syncmode
                        int(sys.argv[12]))                                      # chkptiter
    elif sys.argv[1]=="restart":
        if len(sys.argv)!=12:
            print("!!! Incorrect number of args for restart.")
            print_Usage()
        else:
            restart(sys.argv[2],                                                # checkpt-loadpath
                    int(sys.argv[3]),                                           # start iteration
                    sys.argv[4],                                                # chkp-savepath
                    sys.argv[5],                                                # datapath
                    int(sys.argv[6]),                                           # num iterations
                    int(sys.argv[7]),                                           # batchsize
                    float(sys.argv[8]),                                         # lr-parm
                    float(sys.argv[9]),                                         # init-lr
                    int(sys.argv[10]),                                          # syncmode
                    int(sys.argv[11]))                                          # chkptiter
    elif sys.argv[1]=="eval":
        if len(sys.argv)!=6:
            print("!!! Incorrect number of args for eval.")
            print_Usage()
        else:
            eval(sys.argv[2],                                                   # checkpt-loadpath
                 sys.argv[3],                                                   # datapath
                 int(sys.argv[4]),                                              # batchsize
                 int(sys.argv[5]))                                              # num iterations to sum over
    elif sys.argv[1]=="robustness":
        if len(sys.argv)!=7:
            print("!!! Incorrect number of args for robustness.")
            print_Usage()
        else:
            robustness(int(sys.argv[2]),                                        # adv-steps
                       float(sys.argv[3]),                                      # adv-factor
                       sys.argv[4],                                             # checkpt-loadpath
                       sys.argv[5],                                             # datapath
                       int(sys.argv[6]))                                        # number of images to process

    else:
        print("!!! Unknown mode"+sys.argv[1])
        print_Usage()

pyblc.sncFinalizeMPI()
exit()
