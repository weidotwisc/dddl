"""Bidirectional RNN acoustic model SGD training"""
'''''This file, different from trainiter.py, uses the parameters and gradients in one big buffer flattened by the get_para.py   ''''' 
# ULI
import pyblc                                                                   
import os
import torch
import numpy as np
# ULI
import argparse
import cfg
import h5py
import logging
import math
import os
import pickle
import sys
import tmpcache
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from speechdata import scramble
from speechdata import SubsetSequentialSampler
from speechdata import SpeechHDF5Dataset
import model
from torch.autograd import Variable
from get_para import get_parameters
import torch.distributions as tdist
import dp # weiz 2020-02-06
# To replace w/ PYBLC
#from python_cpp.python._ext import c_side
# To replace w/ PYBLC

# ULI
sync_mode=1  # mpi allreduce
sync_mode=2 # delay by 1 allreduce
sync_mode=3 # sync by weights, not flattened, via ddl
sync_mode=4 # not supported
sync_mode=5 # delayed-1 sync by weights, not flattened, via ddl
# ULI

# WEI  2018-09-17 decentralized sgd
sync_mode=6 # syncp2p
sync_mode=7 # syncp2padv
sync_mode=8 # asyncp2p
sync_mode=9 # asyncp2padv (gossip, chord)
sync_mode=10 # flatten gradients based allreduce, by mpi allreduce
sync_mode=11 # flatten weights based allreduce, by mpi allreduce
sync_mode=12 # flatten gradients based allreduce, by using DDL
sync_mode=13 # flatten weights based one allreduce, by using DDL
sync_mode=14 # flatten gradients async allreduce, by using DDL, see mode 5 
sync_mode=15 # flatten weights async allreduce, by using DDL, see mode 5
sync_mode=16 # asyncp2padv , yi jian chu qiao, shui yu zheng feng
# WEI 2018-09-17 decentralized sgd
sync_mode=21 # allreduce via nccl2.0
sync_mode=22 # delay by 1 allreduce via nccl
sync_mode=88 # added on 2019-03-11
pull_timer_start=0
pull_timer_end=0
pull_timer_stats=[]

push_timer_start=0
push_timer_end=0
push_timer_stats=[]

globalcnt_timer_start = 0 # only useful for the asyncp2p, asyncp2padv (sync_mode = 8,9)
globalcnt_timer_end = 0
globalcnt_timer_stats=[]

iter_timer_start = 0
iter_timer_end = 0
iter_timer_stats = []


## set up mpi rank and gpuid
if(sync_mode !=0): # 2019-03-23, add support for single gpu run
    pyblc.sncInitMPI("dummystring")
    rank = pyblc.sncQRank()
    Nranks = pyblc.sncQNranks()
    print('rank:'+str(rank)+' Nranks:'+str(Nranks))
    _rank=rank
    _world_size=Nranks
    cfg.rank=_rank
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
else:
    rank = 0
    Nranks = 1
    _rank = rank
    _world_size=NRanks


    

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# move the epoch method from model.py to here
iter = 0
_gParams=None
_gGrad=None
_gElmnum=0

################################################################################
def scale_parms(model,factor):
    # for name, param in model.state_dict().items():
    for param in model.parameters():
        if param.requires_grad:
            param.data.mul_(factor)
            
def noise_perturb(model, mean, sigma):
    for param in model.parameters():
        if param.requires_grad:
            sz=param.numel()
            param.data.add_(tdist.Normal(mean, sigma).sample(sz,))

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
# ULI

def dumpPerfLog(epoch, rank):
    logFileName="./perf_log/epoch_"+str(epoch)+"_r"+str(rank)+".log"
    with open(logFileName, "w") as text_file:
        for (t, t1,t2,t3) in zip(iter_timer_stats, pull_timer_stats, push_timer_stats, globalcnt_timer_stats):
            text_file.write("{:.6f}\t{:.6f}\t{:.6f}\t{:.6f}\t{:.6f}\n".format(t,t1,t2,t3,t-(t1+t2+t3)))                   
_gParams=None # Wei added 2018-12-19, to support flatten params and gradients
_gGrad=None # Wei added 2018-12-19 
_gElmnum = 0
bsize = 0
def epoch(net,optimizer,criterion,source):
    global pull_timer_start
    global pull_timer_end
    global pull_timer_stats

    global push_timer_start
    global push_timer_end
    global push_timer_stats

    global globalcnt_timer_start 
    global globalcnt_timer_end
    global globalcnt_timer_stats

    global iter_timer_start
    global iter_timer_end
    global iter_timer_stats
    
    

    rhdl = 0
    global iter
    global _gParams
    global _gGrad
    global _gElmnum
    global bsize
    net.train()
    global logger
    global _world_size
    totLoss = 0.0
    count = 0.0
    wei_cnt = 0
    start = time.perf_counter()
    # ld_cnt = 0
    # _fea=torch.FloatTensor()
    # _lab=torch.FloatTensor()
    
    # for _fea, _lab in source:
    #     ld_cnt = ld_cnt + 1
        #     if(ld_cnt == 1):
    #         break
    #print("fea size:", _fea.size())
    #print("lab size:", _lab.size())

    # ULI
    if sync_mode==1 or sync_mode==2 or sync_mode==4:
        wdscr,bsize = bld_descr(net)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdl = pyblc.sncPrepareCudaHostBuffer(bsize)
        print("prepared host buffer")
        pyblc.sncBroadcastmulti(wdscr,bhdl,1.0)
    elif sync_mode==3 or sync_mode==5 or sync_mode==12 or sync_mode == 13 or sync_mode == 14 or sync_mode ==15: # added sync mode 12 support 2019-12-21
        import pyddl
        if "DDL_OPTIONS" in os.environ:
            ddl_opts = os.environ["DDL_OPTIONS"]
            pyddl.ddl_init(ddl_opts)
        else:
            print("ERROR: Mode 3 requires DDL_OPTIONS to be set!\n")
            exit()
        wdscr,bsize = bld_descr(net)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdlh = pyblc.sncPrepareCudaHostBuffer(bsize)
        bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
        print("prepared dev buffer")
        pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
        if(sync_mode == 14):
            _gElmnum = count_parameters(net)
            bsize = _gElmnum * 4
            print("Prep buf for number of bytes in parameters "+str(bsize))
            
            bhdltmp = pyblc.sncPrepareCudaDevBuffer(bsize) # the tmp buffer 2019-01-04 note we need two buffers for async grad
        
            print("prepared dev buffer w/ bhdltmp, ", str(bhdltmp))
        if(sync_mode == 15):
            _gElmnum = count_parameters(net)
            bsize = _gElmnum * 4
            print("Prep buf for number of bytes in parameters "+str(bsize))
    elif sync_mode==6: # syncp2p Wei 2018-09-18
        wdscr,bsize = bld_descr(net)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
        print("prepared dev buffer")
        pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
    elif sync_mode==7: # syncp2padv Wei 2018-09-27
        wdscr,bsize = bld_descr(net)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
        print("prepared dev buffer")
        pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
    elif sync_mode==8: # asyncp2p Wei 2018-10-02
        wdscr,bsize = bld_descr(net)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
        print("prepared dev buffer")
        pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
        pyblc.p2p_asyncSetMinibatchPerEpoch(int(quota_per_learner*_world_size/accumulation_steps)) # added 2019-02-01 add the set logistics call in the beginning, 2020-04-01 consider accumulation steps
        pyblc.p2p_asyncSetTotalEpochs(1)
    elif sync_mode==88: # asyncp2psuper 2019-03-17
        wdscr,bsize = bld_descr(net)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
        print("prepared dev buffer")
        pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
        pyblc.p2p_asyncSuperSetMinibatchPerEpoch(int(quota_per_learner*_world_size/accumulation_steps)) # weiz added 2019-02-01 add the set logistics call in the beginning 2020-04-01
        pyblc.p2p_asyncSuperSetTotalEpochs(1)
    elif sync_mode == 16: # asyncadv
        wdscr,bsize = bld_descr(net) # added 2019-02-01 for asynp2padv add the bcast call at the begining. TODO:TESTING
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
        print("prepared dev buffer")
        pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
        # step 0 count element number
        _gElmnum = count_parameters(net)
        bsize = _gElmnum *4
        # step 1 set the minibatch epoch related info for bookeeping
        pyblc.p2p_asyncAdvSetMinibatchPerEpoch(int(quota_per_learner*_world_size/accumulation_steps)) # weiz 2020-04-01
        pyblc.p2p_asyncAdvSetTotalEpochs(1)
        # step 2 set the extraLines
        pyblc.p2p_asyncAdvSetExtraLines(cfg.extraLines)
        # step 3 init CPU optimizer
        pyblc.p2p_asyncAdvInitCPUOptimizer(cfg.lr, cfg.weight_decay, cfg.momentum, 0, cfg.dampening, cfg.nesterov, _gElmnum) # lr decay is 0
    elif sync_mode==21: # allreduce via nccl2
        wdscr,bsize = bld_descr(net)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdld = pyblc.sncPrepareCudaDevBuffer(bsize)
        pyblc.sncBroadcastmulti(wdscr,bhdld,1.0)
    elif sync_mode==22: # allreduce via nccl2
        wdscr,bsize = bld_descr(net)
        print("Prep buf for number of bytes in parameters "+str(bsize))
        bhdld_lastround = pyblc.sncPrepareCudaDevBuffer(bsize)
        pyblc.sncBroadcastmulti(wdscr,bhdld_lastround,1.0)
    # ULI

    
    _epoch=1 # only useful for sync_mode 8 and sync_mode 16
    finished=0
    
    while(0 == finished):            
        for fea, lab in source:
            
            iter_timer_start = time.perf_counter()
            ##        while True:
            #s = time.perf_counter()
            fea = Variable(fea.cuda())
            #fea = Variable(_fea.cuda())
            #e = time.perf_counter()
            #logger.debug("fea time = {:.12f}s".format(e-s))
        
            #s = time.perf_counter()
            #lab = Variable(_lab.long().view(-1).cuda())
            lab = Variable(lab.long().view(-1).cuda())
            #e = time.perf_counter()
            #logger.debug("lab time = {:.12f}s".format(e-s))
        
            #s = time.perf_counter()
            if(iter % accumulation_steps ==0): # weiz 2020-04-01
                optimizer.zero_grad()
            #e = time.perf_counter()
            #logger.debug("zero time = {:.12f}s".format(e-s))
        
            
            
            if(iter == 1 and (sync_mode==10 or sync_mode==11 or sync_mode==12 or sync_mode == 13 or sync_mode == 14 or 
                              sync_mode ==15 or sync_mode==16)): # added by Wei 2018-12-19
                _gParams,_gGrad=get_parameters(net)
                _gElmnum = torch.numel(_gParams)
                logger.debug("rank{} _gParams.data_ptr():{}, _gParams.storage().data_ptr():{}, _gElmnum{}".format(_rank, _gParams.data_ptr(), _gParams.storage().data_ptr(), _gElmnum))
                pyblc.p2p_weiBcast(_gParams.storage().data_ptr(), _gElmnum)
            if(sync_mode == 16): # added on 2019-01-11, pull weights before doing foward in asyncadv
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pull_timer_start = time.perf_counter()
                    if(iter >=1):
                        pyblc.p2p_asyncAdvPullWeights(_gParams.storage().data_ptr(), _gElmnum)
                    pull_timer_end = time.perf_counter()
               
            #s = time.perf_counter()
            out = net(fea) # 2019-01-11, out=net(fea) used be before the previous if(iter==1...) clause, if it breaks, move it back
            #s = time.perf_counter()
            #logger.debug("forward time = {:.12f}s".format(e-s))
            loss = criterion(out,lab)
            #e = time.perf_counter()
            #logger.debug("crit time = {:.12f}s".format(e-s))
        
            #s = time.perf_counter()
            loss = loss / accumulation_steps # weiz 2020-04-01 assuming loss function is averaging, so we keep learning rate consistent w/ args.batch_size
            loss.backward()
            # weiz 2021-05-23, straggler beginning
            if(args.delay != 0):
                if(args.delay_rank == _rank):
                    time.sleep(args.delay)
            # weiz 2021-05-23, stragger end
            #e = time.perf_counter()
            #logger.debug("backward time = {:.12f}s".format(e-s))
            
            #s = time.perf_counter()
            total_norm = nn.utils.clip_grad_norm(net.parameters(), net.clip)
            if net.clip / (total_norm + 1e-6) < 1:
                net.clipN += 1
                #e = time.perf_counter()
                #logger.debug("clip time = {:.12f}s".format(e-s))
            if(args.algo != 0):
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    dp.weiz_perturb_grad(net, args.algo, args)
            if(args.stats):
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    dp.weiz_stats_grad(net)
                    dp.weiz_stats_weights(net)
            # ULI
            if sync_mode==2 and rhdl!=0:
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pull_timer_start = time.perf_counter()
                    pyblc.sncWaitreducemulti(rhdl)                                   # make sure background comp finished 
                    pyblc.sncRetrievereducemulti(wdscr,bhdl,1.0/Nranks)
                    pull_timer_end = time.perf_counter()
                    rhdl=0
            elif sync_mode==5 and rhdl!=0:
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pull_timer_start = time.perf_counter()
                    pyddl.ddl_retrievereduce(rhdl)
                    pyblc.sncDistribFloatBuffers(wdscr,bhdld,1.0/Nranks) 
                    pull_timer_end = time.perf_counter()
            elif sync_mode==7:
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pull_timer_start = time.perf_counter()
                    if(iter % args.k_step == 0): # added on 2020-03-23
                        pyblc.p2p_syncAdvPullWeights(wdscr,bhdld)
                    pull_timer_end = time.perf_counter()
            elif sync_mode==8:
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pull_timer_start = time.perf_counter()
                    pyblc.p2p_asyncPullWeights(wdscr,bhdld)
                    pull_timer_end = time.perf_counter()
            elif sync_mode==88: # added on 2019-03-17
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pull_timer_start = time.perf_counter()
                    pyblc.p2p_asyncSuperPullWeights(wdscr,bhdld, group_size)
                    pull_timer_end = time.perf_counter()
            elif sync_mode == 10: # Wei added 2018-12-19 gradients based allreduce
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    if(iter >=1):
                        pyblc.p2p_weiAllreduce(_gGrad.storage().data_ptr(), _gElmnum) # it is just a plain allreduce
                        _gGrad.div_(_world_size) # INPLACE division! 2018-12-20
            elif sync_mode == 12: # Wei added 2018-12-21 gradients based allreduce
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    if(iter >=1):
                        rv = pyddl.ddl_allreduce_sum(_gGrad.storage().data_ptr(), _gElmnum)
                        if rv != 0:
                            print(" PyDDL return code not 0! "+str(rv))
                        _gGrad.div_(_world_size) # div_() not div() INPLACE division! 2018-12-20
            elif sync_mode == 14: # 2019-01-02 async gradients
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    if(iter >=1): # retrieve, tmp = 
                        pyddl.ddl_retrievereduce(rhdl) # 
                        pyblc.auxCuMemCopy(bhdltmp, bhdld, bsize) # tmp <- reduce_buffer (the last round of allreduce)
                        pyblc.auxCuMemCopy(bhdld, _gGrad.storage().data_ptr(), bsize) # reduce_bufer <- g (about to allreduce this round of gradients)
                        rhdl = pyddl.ddl_submitreduce(bhdld,_gElmnum) # submit allreduce
                        pyblc.auxCuMemCopy(_gGrad.storage().data_ptr(), bhdltmp, bsize) # g <- tmp, i.e., to optimize.step() over the last round of allreduced-gradients
                        _gGrad.div_(_world_size)
            elif sync_mode == 15 and rhdl!=0:
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    if(iter >= 1): # note when iter==1, the allreduce has not been submitted ,so bhdld doesnt have any valid values. but we have the rhdl!=0 guard which means, only the first submit was called it will be used.
                        pyddl.ddl_retrievereduce(rhdl) #
                        pyblc.auxCuMemCopy(_gParams.storage().data_ptr(), bhdld, bsize) # w <-reduce_buffer
                        _gParams.div_(_world_size) # IN PLACE division damn it! 2019-02-12
            elif sync_mode == 16:   # added 2019-01-11, asyncp2padv
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    push_timer_start = time.perf_counter()
                    if(iter >=1):
                        pyblc.p2p_asyncAdvPushGradients(_gGrad.storage().data_ptr(), _gElmnum)
                    push_timer_end = time.perf_counter()
            elif sync_mode==22: # added 2019-02-24 , simulating async weights via ddl for now, just use a buffer
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pull_timer_start = time.perf_counter()
                    pyblc.sncN2Allreduce(bhdld_lastround,int(bsize/4),0)
                    pyblc.sncDistribBuffers(wdscr,bhdld_lastround)
                    scale_parms(net,1.0/Nranks)
                    pull_timer_end = time.perf_counter()
                
            #s= time.perf_counter()
            if(sync_mode != 14 or iter !=1): # 2018-01-04, optimizer.step() will always be called except when async gradients and at the first gradient, where we discard the first gradients to make sure all future weights are the same all across learners and then strikes the big difference between async_weights and async_gradients
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    optimizer.step() # TODO 2018-01-11, need to think if we need to something special for sync_mode 16
        
            if sync_mode==1:
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pull_timer_start = time.perf_counter()
                    pyblc.sncAllreducemulti(wdscr,bhdl,1.0/Nranks)
                    pull_timer_end = time.perf_counter()
            elif sync_mode==2:
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    push_timer_start = time.perf_counter()
                    rhdl = pyblc.sncSubmitreducemulti(wdscr,bhdl,1.0)
                    push_timer_end = time.perf_counter()
            elif sync_mode==3:
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pull_timer_start = time.perf_counter()
                    pyblc.sncGatherFloatBuffers(wdscr,bhdld)
                    rv = pyddl.ddl_allreduce_sum(bhdld,int(bsize/4))
                    if rv != 0:
                        print(" PyDDL return code not 0! "+str(rv))
                        pyblc.sncDistribFloatBuffers(wdscr,bhdld,1.0/Nranks)
                    if(args.syncnoise != 0):
                        noise_perturb(net, 0, args.syncnoise)
                    pull_timer_end = time.perf_counter()
            elif sync_mode==5:
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    push_timer_start = time.perf_counter()
                    pyblc.sncGatherFloatBuffers(wdscr,bhdld)  
                    rhdl = pyddl.ddl_submitreduce(bhdld,int(bsize/4))
                    push_timer_end = time.perf_counter()
            elif sync_mode==6:
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pull_timer_start = time.perf_counter()
                    pyblc.p2p_syncPushPullWeights(wdscr,bhdld) ## followed sncBroadcastmulti
                    pull_timer_end = time.perf_counter()
            elif sync_mode==7:
                if( (iter+1) % (accumulation_steps*args.k_step)==0 ): # weiz 2020-04-01
                    push_timer_start = time.perf_counter()
                    pyblc.p2p_syncAdvPushWeights(wdscr, bhdld)
                    push_timer_end = time.perf_counter();
            elif sync_mode==8:    
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    push_timer_start = time.perf_counter()
                    pyblc.p2p_asyncPushWeights(wdscr, bhdld)
                    push_timer_end = time.perf_counter()
            elif sync_mode==88:
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    push_timer_start = time.perf_counter()
                    pyblc.p2p_asyncSuperPushWeights(wdscr, bhdld)
                    push_timer_end = time.perf_counter()
            elif sync_mode == 11: # Wei added 2018-12-19, weights based allreduce
                if(iter >=1):
                    pyblc.p2p_weiAllreduce(_gParams.storage().data_ptr(), _gElmnum)
                    _gParams.div_(_world_size) # INPLACE division!! 2018-12-20
            elif sync_mode == 13: # Wei added 2018-12-21, weights based allreduce by using DDL
                if(iter >=1):
                    if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                        rv = pyddl.ddl_allreduce_sum(_gParams.storage().data_ptr(), _gElmnum)
                        if rv != 0:
                            print(" PyDDL return code not 0! "+str(rv))
                        _gParams.div_(_world_size) # INPLACE division!! 2018-12-20
            elif sync_mode == 15: # 2019-01-02 async weights
                if(iter >=1): # retrieve, tmp =
                    if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                        pyblc.auxCuMemCopy(bhdld, _gParams.storage().data_ptr(), bsize) # tmp <- reduce_buffer (the last round of allreduce)
                        rhdl = pyddl.ddl_submitreduce(bhdld,_gElmnum) # submit allreduce
            elif sync_mode==21: # added 2019-02-24
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pull_timer_start = time.perf_counter()
                    pyblc.sncGatherBuffers(wdscr,bhdld)
                    pyblc.sncN2Allreduce(bhdld,int(bsize/4),0)
                    pyblc.sncDistribBuffers(wdscr,bhdld)
                    scale_parms(net,1.0/Nranks)
                    pull_timer_end = time.perf_counter()
                    if(args.noise !=0 ): # weiz 2020-05-20 add noise to see if sync can jump out
                        dp.weiz_perturb_weights(net, args.noise)
            elif sync_mode==22: # added 2019-02-24, simulation of async weights via nccl
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    pyblc.sncGatherBuffers(wdscr,bhdld_lastround)
           
                
            totLoss += loss.data.item() * fea.data.size()[0]*accumulation_steps # add .item() on 2019-03-11, so that pytorch 1.0.0 is happy 2020-04-01 also considers the accumulation step
            count += fea.data.size()[0]
             # Wei 2018-10-03, logic in place to break out other async loop
            if(sync_mode == 8):
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    globalcnt_timer_start = time.perf_counter()
                    _epoch = pyblc.p2p_asyncGetEpoch();
                    globalcnt_timer_end = time.perf_counter()
                    if(_epoch > 1):
                        finished = 1
                        break
            if(sync_mode == 88):
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    globalcnt_timer_start = time.perf_counter()
                    _epoch = pyblc.p2p_asyncSuperGetEpoch();
                    globalcnt_timer_end = time.perf_counter()
                    if(_epoch > 1):
                        end = time.perf_counter()  
                        #logger.debug("total time = {:.12f}s cnt {}".format(end-start, wei_cnt))
                        logger.debug("rank{} total time = {:.12f}s cnt {}".format(_rank,end-start, wei_cnt))
                        logger.debug("rank {:d} about to allreduce".format(_rank))
                        pyblc.sncAllreducemulti(wdscr,bhdld,1.0/Nranks) # added by Wei 2018-10-05 for decentralized one we average weights in the end

                        return totLoss/count
                    # print("quit r"+str(_rank)+"\n")
                    # finished = 1
                    # break
            if(sync_mode == 16):
                if( (iter+1) % accumulation_steps==0 ): # weiz 2020-04-01
                    globalcnt_timer_start = time.perf_counter()
                    if(iter >=1):
                        _epoch = pyblc.p2p_asyncAdvGetEpoch();
                    globalcnt_timer_end = time.perf_counter()
                    if(_epoch > 1):
                        finished = 1
                        break
            iter_timer_end = time.perf_counter()
            wei_cnt = wei_cnt + 1
            iter = iter + 1
            if(_rank == 0):
                if( (iter) % accumulation_steps==0 ): # weiz 2020-04-01
                    logger.debug("r{:d} loss = {:.12f}".format(_rank, totLoss/count))
                    logger.debug("one iter time = {:.12f}s".format(iter_timer_end - iter_timer_start))
            if( (iter) % accumulation_steps==0 ): # weiz 2020-04-01
                iter_timer_stats.append(iter_timer_end - iter_timer_start)
                pull_timer_stats.append(pull_timer_end - pull_timer_start)
                push_timer_stats.append(push_timer_end - push_timer_start)
                globalcnt_timer_stats.append(globalcnt_timer_end - globalcnt_timer_start)
           
                
            
           
        ## end of for fea,label in source loop
        if(sync_mode != 8 and sync_mode != 16 and sync_mode != 88): # 2019-01-14, WEI, loop termination condition for sync_mode 16 added
            finished = 1
    # ULI
    if sync_mode==2 and rhdl==0 and iter!=0:
        print("ERROR in retrieval!, no rhdl")
    if sync_mode==2 and rhdl!=0:
        pyblc.sncWaitreducemulti(rhdl)                                   # make sure background comp finished 
        pyblc.sncRetrievereducemulti(wdscr,bhdl,1.0/Nranks)
        rhdl=0   
    if sync_mode==5 and rhdl!=0: # bug fix 2018-09-12, Wei: so that every learner gets the same weight in the end
        pyddl.ddl_retrievereduce(rhdl)
        pyblc.sncDistribFloatBuffers(wdscr,bhdld,1.0/Nranks) 
        
    if sync_mode == 6 or sync_mode ==7 or sync_mode ==8 or sync_mode ==88:
        logger.debug("rank {:d} about to allreduce".format(_rank))
        #pyblc.sncAllreducemulti(wdscr,bhdld,1.0/Nranks) # added by Wei 2018-10-05 for decentralized one we average weights in the end
    if sync_mode == 16: # added by Wei , 2019-01-14 do an allreduce in the end
        pyblc.p2p_weiAllreduce(_gParams.storage().data_ptr(), _gElmnum) # it is just a plain allreduce
        _gParams.div_(_world_size) # INPLACE division!! 
    if sync_mode==22:
        pyblc.sncAllreducemulti(wdscr,bhdld_lastround,1.0/Nranks) # added by Wei 2018-10-05 for decentralized one we average weights in the end
    # ULI
    

    end = time.perf_counter()  
    #logger.debug("total time = {:.12f}s cnt {}".format(end-start, wei_cnt))
    logger.debug("rank{} total time = {:.12f}s cnt {}".format(_rank,end-start, wei_cnt))
    return totLoss/count

def loss(net,criterion,source):
    net.eval()
    loss = 0.0
    count = 0.0
    for fea, lab in source:
        fea = Variable(fea.cuda(),volatile=True)
        lab = Variable(lab.long().view(-1).cuda())
        out = net(fea)
        loss += criterion(out,lab).data.item() * fea.data.size()[0]
        count += fea.data.size()[0]
    return loss/count


#import importlib # Wei 2018-02-15
#importlib.reload(sys) ## Wei 2018-02-15
#sys.setdefaultencoding("utf-8") ## Wei 2018-02-15
# handle command-line arguments
parser = argparse.ArgumentParser(__doc__)
parser.add_argument('--itr',default=0,type=int,help='iteration')
parser.add_argument('--part',default=0,type=int,help='subiteration')
parser.add_argument('--partN',default=1,type=int,help='# subiterations')
parser.add_argument('--batch',default=cfg.batchN,type=int,help='batch size') # 2020-04-01, batch means the virtual page size, i.e. effective batch size, when we need to accumulate batch to combat GPU memory limit, cfg.batchN is the "physical page"
parser.add_argument('--batchN', default=cfg.batchN,type=int, help='physical batch size') # 2020-04-01, the batch size that fit on GPU
parser.add_argument('--lr',default=cfg.lr,type=float,help='initial learning rate')
parser.add_argument('--dropout',default=cfg.dropout,type=float,help='dropout rate')
parser.add_argument('--momentum',default=cfg.momentum,type=float,help='momentum')
parser.add_argument('--log',default='INFO',type=str,help='logging level')
parser.add_argument('--anneal',default=10,type=int,
                    help='Iteration to begin annealing')
parser.add_argument('--factor',default=math.sqrt(0.5),type=float,
                    help='annealing factor')

parser.add_argument('--perf', action='store_true')
parser.add_argument('--syncmode', default=0, type=int, help='sync mode [0-16]')
parser.add_argument('--extraLines', default=0, type=int, help='extraLines, 0 means asyncadv, -1 means chord, others mean the extra comm lines added in asyncpadv')
parser.add_argument('--groupsize', default=4,  type=int, help="group size in sync mode 88, means how many learners in a nccl group")
parser.add_argument('--syncnoise', default=0, type=float, help="sync mode noise (sigma) so that may get sgd out of local optimim")
# weiz 2020-01-09, add differential privacy
parser.add_argument('--algo', default=0, type=int, help='0:baseline, 1-6, per Jie pdf')
parser.add_argument('--stop_clipping', action='store_true', help='turned on when we dont need to clip gradients, but sitll need C to calculate noise by c*sigma')
parser.add_argument('--clipping', '-c', default=0, type=float, help='clipping parameter, if 0 it means no clipping')
parser.add_argument('--sigma', '-s', default=0, type=float, help='sigma')
parser.add_argument('--stats', action='store_true', help='collect min, max, 2-norm of gradients, for each learner')
# end of weiz 2020-01-09, add differential privacy
parser.add_argument('--k_step', '-k', default=1, type=int, help='how many steps of weights update before communiation') # added 2020-03-23
parser.add_argument('--noise', default=0, type=float, help='add noise, it is the standard deviation of the normal distribution') # added 2020-05-20 introduce noise and see if it can help jump out of sync large batch 

# weiz 2021-05-23 add straggler effect beginning
parser.add_argument('--delay', default=0, type=float, help="create straggler time ")
parser.add_argument('--delay_rank', default=1, type=int, help="create straggler rank")
# weiz 2021-05-23 add stragger effect end
args = parser.parse_args()

sync_mode=args.syncmode # added by Wei 2018-10-11
group_size = args.groupsize # added by Wei 2019-03-17
print("sync_mode:", str(sync_mode))

# configuration modifier
# 2020-04-01 by weiz so that batchN 
cfg.batchN   = args.batchN # commented out 2020-04-01 
if((args.batch%cfg.batchN!=0) or (args.batch<cfg.batchN)):
    print("args.batch should be a multiple of cfg.batchN")
    sys.exit(-1)
accumulation_steps = args.batch / cfg.batchN
print("accumulation_steps : ", accumulation_steps)
    
cfg.dropout  = args.dropout
cfg.momentum = args.momentum
cfg.extraLines = args.extraLines
if cfg.momentum == 0.0:
    cfg.nesterov = False
# scale down learning rate based on momentum (aim for same steady-state)
cfg.lr       = args.lr * (1.0 - cfg.momentum)
#if(args.itr == 0):
    #cfg.lr = cfg.lr / 2 # Wei's hack 2018-4-14, use half learning rate to warmup, on 2019-03-17, Wei decided to forgo this hack, as it was 
cfg.paramDir = os.path.join(cfg.paramDir,str(cfg.batchN),str(args.lr),
                            str(cfg.dropout),str(args.momentum),
                            str(args.anneal))

# output directory
try:
    if(_rank == 0): ## Wei 2018-04-11 only one guy does this
        os.makedirs(cfg.paramDir)
except:
    if not os.path.isdir(cfg.paramDir):
        raise
# configure event logging
fmt = '%(asctime)s - %(levelname)-8s - %(name)-8s - %(message)s'
numeric_level = getattr(logging, args.log.upper(), None)
if not isinstance(numeric_level, int):
    raise ValueError('Invalid log level: %s' % args.log)
logging.basicConfig(format=fmt,level=numeric_level,stream=sys.stdout)
logger = logging.getLogger('trainiter.py')


# set the seed for reproducibility
if args.itr == 0 and args.part == 0:
    # torch.manual_seed(cfg.seed)
    # if torch.cuda.is_available():
    #     torch.cuda.manual_seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)
else:
    ckpt = args.itr if args.part == 0 else args.itr + 1
    logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.rng'%(ckpt))))
    rng_state = torch.load(os.path.join(cfg.paramDir,'%d.rank%d.rng'%(ckpt, _rank)))
    torch.set_rng_state(rng_state)
    if torch.cuda.is_available():
        logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.curng'%(ckpt))))
        rng_state = torch.load(os.path.join(cfg.paramDir,'%d.rank%d.curng'%(ckpt, _rank)))
        torch.cuda.set_rng_state(rng_state)
    
# cache data in /tmp for speed -- class cleans up on exit
# cache = tmpcache.TmpCache()
# trainData = cache.cache(cfg.trainData)
# heldData = cache.cache(cfg.heldData)
trainData = cfg.trainData
heldData = cfg.heldData
# training data
logger.debug('Setting up training data access')

# 2019-07-13, weiz used to open file eagerly , lets try open it lazily to avoid the shameful h5py not process safe problem 
# trnF = h5py.File(trainData,'r')
# 2019-07-13

# assume index file is generated separately
trnD = SpeechHDF5Dataset(trainData,cfg.seqN,cfg.indexFile)
#trnD = SpeechHDF5Dataset(trainData,cfg.seqN) # weiz 2019-09-11

# note below is Wei's hack so that we dont write into the same file
step = scramble(cfg.seqN)[args.itr%cfg.seqN] # 2019-02-18, Wei add %cfg.seqN part so that index is within bound when we try more than 20 epochs
indexL = [i for i in range(step,len(trnD),cfg.seqN)]
randL  = [indexL[j] for j in torch.randperm(len(indexL))]
inc = float(len(indexL)) / args.partN
beg = int(args.part * inc) # Wei instead of i, we put args.part here
end = len(indexL) if args.part == args.partN - 1 else int((args.part+1)*inc)
partL=randL[beg:end]
##if(args.solver != 'single'):
if sync_mode==1 or sync_mode==2 or sync_mode==4 or sync_mode==3 or sync_mode==5 or sync_mode==6 or sync_mode==7 or sync_mode ==8 or sync_mode ==9 or sync_mode == 10 or sync_mode == 11 or sync_mode==12 or sync_mode==13 or sync_mode==14 or sync_mode==15 or sync_mode==16 or sync_mode==21 or sync_mode==22 or sync_mode == 88: # don't forget to add sync_mode support here to distribute training data! 2018-12-19
    partFile = os.path.join(cfg.paramDir,'part.epoch%d'%(args.itr))
    if(_rank == 0):
        with open(partFile,'wb') as partF:
            pickle.dump(randL[beg:end],partF,pickle.HIGHEST_PROTOCOL)
    pyblc.sncBarrier()
    # PY_BLC
    #c_side.py_mpi_barrier()
    # end of PY_BLC
    with open(partFile,'rb') as partF:
        partL = pickle.load(partF)
        totalSz = len(partL)
        _sz = (totalSz//_world_size)+1 # sz per learner
        szDiff = _sz*_world_size - totalSz
        partL = partL + [partL[i] for i in range(szDiff)]
        partLs = [partL[i*_sz:(i+1)*_sz] for i in range(_world_size)]
        partL = partLs[_rank]

# end of Wei's hack
#trnS = SubsetSequentialSampler(partL)
quota_per_learner=math.ceil(float(len(partL))/float(cfg.batchN))
logger.info('trnD len: %d, partL len: %d, quota_per_learner: %d', len(trnD), len(partL), quota_per_learner)

if(sync_mode==8 or sync_mode==88): # bug fixed, only async mode, we apply this trick
    partL = partL+partL+partL # weiz 2019-09-11, weiz, a hack to make dataloader in the end not overkill
trnS = SubsetSequentialSampler(partL)
trnLoader = DataLoader(trnD,batch_size=cfg.batchN,sampler=trnS,num_workers=3,pin_memory=True)

# held-out data
logger.debug('Setting up held-out data access')
# 2019-07-13 weiz open file in SpeechHDF5Dataset class
# hldF = h5py.File(heldData,'r')
hldD = SpeechHDF5Dataset(heldData,cfg.seqN)
hldS = SubsetSequentialSampler(hldD.nonoverlapping())
hldLoader = DataLoader(hldD,batch_size=cfg.batchN,sampler=hldS,num_workers=1,pin_memory=True)

# initialize the model
logger.debug('Initializing model')
logger.debug('CUDNN OK? %s' % (torch.backends.cudnn.is_acceptable(torch.cuda.FloatTensor(1))))
logger.debug('CUDNN-VERSION= %d' % (torch.backends.cudnn.version()))
rnn  = model.RNNModel(cfg.type_,cfg.inN,cfg.hidN,cfg.layerN,cfg.projN,
                      cfg.outN,clip=cfg.clip,dropout=cfg.dropout)
if args.itr == 0 and args.part == 0:
    if(_rank == 0): # Wei's hack
        torch.save(rnn.state_dict(), os.path.join(cfg.paramDir,'%d.rnn'%(args.itr)))
else:
    ckpt = args.itr if args.part == 0 else args.itr + 1
    logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.rnn'%(ckpt))))
    rnn.load_state_dict(torch.load(os.path.join(cfg.paramDir,'%d.rnn'%(ckpt))))

# added by Wei 2018-03-05 data parallel 
##rnn = nn.DataParallel(rnn)


rnn.cuda()


# initialize the optimizer and loss, with annealing
logger.debug('Initializing optimizer')

optimizer = optim.SGD(rnn.parameters(),cfg.lr,cfg.momentum,
                      cfg.dampening,cfg.weight_decay,cfg.nesterov)
if args.itr != 0 or args.part != 0:
    ckpt = args.itr if args.part == 0 else args.itr + 1
    logger.info('Loading %s'%(os.path.join(cfg.paramDir,'%d.opt'%(ckpt))))
    optimizer.load_state_dict(torch.load(os.path.join(cfg.paramDir,'%d.opt'%(ckpt))))

if (args.itr < args.anneal and sync_mode != 0): # 2019-03-23, add support for single gpu run
    _lr_scaling = float(_world_size * args.batch) / 256.0 * args.k_step # add multiply w/ args.k_step on 2020-03-26, 2020-04-01, multiply w/ args.batch instead of cfg.batchN
    last_lr = optimizer.param_groups[0]['lr']
    orig_lr = args.lr * (1.0 - cfg.momentum)
    #logger.debug('last_lr %f orig_lr %f at epoch %d' %(last_lr, orig_lr, args.itr))
    optimizer.param_groups[0]['lr'] = last_lr + (orig_lr*(_lr_scaling-1)/(args.anneal))
    #logger.debug('real_lr %f at epoch %d' %(optimizer.param_groups[0]['lr'], args.itr))
    cfg.lr = optimizer.param_groups[0]['lr'] # added 2019-01-14, so that the real lr used in cpu optimizer is the real lr

if args.itr >= args.anneal and args.part == 0:
    optimizer.param_groups[0]['lr'] *= args.factor
    cfg.lr = optimizer.param_groups[0]['lr'] # added 2019-01-14, so that the real lr used in cpu optimizer is the real lr

logger.debug('real_lr %f at epoch %d' %(optimizer.param_groups[0]['lr'], args.itr))

xent = nn.CrossEntropyLoss()
xent.cuda()
n_elems = count_parameters(rnn)
logger.info("RNN #elems {}".format(n_elems))
# train model
logger.debug('Starting epoch %d part %d' % (args.itr, args.part))
trnLoss = epoch(rnn, optimizer,xent,trnLoader) # Wei added on 2018-03-08
logger.debug('Total # clipping events= %d' % (rnn.clipN))
logger.info('train loss = %f'%(trnLoss))
dumpPerfLog(args.itr, _rank)
#sys.exit(0) # hacks added by Wei, added on 2018-02-27
#compute held-out loss
logger.debug('Computing held-out loss')
hldLoss = loss(rnn, xent,hldLoader) # Wei added on 2018-03-08
print('Loss=',hldLoss)
logger.info('epoch= %d part= %d train= %f held: %f lr: %f' % 
            (args.itr, args.part, trnLoss, hldLoss,
             optimizer.param_groups[0]['lr']))

# save parameters

if(_rank == 0):
    logger.info('Saving %s'%(os.path.join(cfg.paramDir,'%d.rnn'%(args.itr+1))))
    
    torch.save(rnn.state_dict(), os.path.join(cfg.paramDir,'%d.rnn'%(args.itr+1)))
    logger.info('Saving %s'%(os.path.join(cfg.paramDir,'%d.opt'%(args.itr+1))))
    torch.save(optimizer.state_dict(), os.path.join(cfg.paramDir,'%d.opt'%(args.itr+1)))

logger.info('Saving %s'%(os.path.join(cfg.paramDir,'%d.rank%d.rng'%(args.itr+1,_rank))))
torch.save(torch.get_rng_state(),os.path.join(cfg.paramDir,'%d.rank%d.rng'%(args.itr+1,_rank)))
if torch.cuda.is_available():
    logger.info('Saving %s'%(os.path.join(cfg.paramDir,'%d.rank%d.curng'%(args.itr+1,_rank))))
    torch.save(torch.cuda.get_rng_state(),os.path.join(cfg.paramDir,'%d.rank%d.curng'%(args.itr+1, _rank)))
    

# clean up gracefully
# 2019-07-13, weiz we should close h5py file, but i don't know how to ask all forked dataloader processes to close them TODO!!
#trnF.close()
#hldF.close()
# 2019-07-13
if(sync_mode != 0):
    pyblc.sncBarrier()
    pyblc.sncFinalizeMPI()
