--
--  Copyright (c) 2016, Facebook, Inc.
--  All rights reserved.
--
--  This source code is licensed under the BSD-style license found in the
--  LICENSE file in the root directory of this source tree. An additional grant
--  of patent rights can be found in the PATENTS file in the same directory.
--
--  The training loop and learning rate schedule
--

local optim = require 'optim'
local M = {}
local Trainer = torch.class('resnet.Trainer', M)
require 'wei_sgd'
require 'sys'

solver_type=''
function init_dlcomm_related(opt, parameters)
--- added by Wei 2017-08-12

   if(opt.test_mysgd or opt.solver == 'asyncp2padv') then -- dlcomm is required and optim_sgd will be used
      -- setup optim_sgd
      dlcomm.optim_sgd_set_lr(opt.LR)
      dlcomm.optim_sgd_set_wd(opt.weightDecay)
      dlcomm.optim_sgd_set_mom(opt.momentum)
      dlcomm.optim_sgd_set_lrd(0)
      dlcomm.optim_sgd_set_damp(0) 
      dlcomm.optim_sgd_set_nesterov(1) -- nesterov is true
      dlcomm.optim_sgd_init(parameters:size()[1])
      if(opt.test_mysgd) then
	 self.cpu_parameters = parameters:clone():float()
	 self.cpu_gradParameters = gradParameters:clone():float()
	 self.cpyTimer = torch.Timer()
	 self.sgdTimer = torch.Timer()
	 self.cpyTotalTime = 0
	 self.sgdTotalTime = 0
      end
   end

   if(opt.solver ~= "single") then -- dlcomm is required
      --dlcomm.init_mt()
      
      if(opt.solver == "syncp2p") then
	 dlcomm.syncp2p_init(parameters:size()[1])
      elseif(opt.solver == "syncp2padv") then
	 dlcomm.syncp2padv_init(parameters:size()[1])
      elseif(opt.solver == "asyncp2p") then
	 dlcomm.asyncp2p_init(parameters:size()[1])
	 dlcomm.asyncp2p_set_minibatch_per_epoch(opt.sample_num/opt.batchSize)
	 dlcomm.asyncp2p_set_total_epochs(opt.nEpochs)
	 print('asyncp2p set total_epochs ', opt.nEpochs)
      elseif(opt.solver == "asyncp2padv") then
	 dlcomm.asyncp2padv_init(parameters:size()[1], opt.extraLines)
	 dlcomm.asyncp2padv_set_minibatch_per_epoch(opt.sample_num/opt.batchSize)
	 dlcomm.asyncp2padv_set_total_epochs(opt.nEpochs) -- added on 2017-09-20
      end
      if(true or opt.solver == "allreduce" or opt.solver == "syncp2p") then
	 parameters:div(4)
	 dlcomm.bcast(parameters, parameters:size()[1]) -- fix 2018-01-23 async case start with different weights seem to give better convergence.
	 --dlcomm.allreduce(parameters, parameters:size()[1])
	 --parameters:div(world_size)
      end
      if(opt.solver == "asyncp2p" ) then
	 
	 dlcomm.asyncp2p_init_wbuf(parameters)
	 
      end
      if(opt.solver == "asyncp2padv") then
	 dlcomm.asyncp2padv_init_wbuf(parameters)
      end
   end
   --- added by Wei 2017-08-12


end


function Trainer:__init(model, criterion, opt, optimState)
   self.model = model
   self.criterion = criterion
   self.optimState = optimState or {
      learningRate = opt.LR,
      learningRateDecay = 0.0,
      momentum = opt.momentum,
      nesterov = true,
      dampening = 0.0,
      weightDecay = opt.weightDecay,
   }
   opt.perf = (opt.perf~='false')
   opt.test_mysgd = (opt.test_mysgd~='false')
   self.opt = opt
   
   self.params, self.gradParams = model:getParameters()
   parameters = self.params
   gradParameters = self.gradParams
   gradParameters:zero()
   print(opt.dataset,'res-',opt.depth, ' params size: ', parameters:size()[1])
   if(opt.s2a > 0) then
      solver_type = opt.solver
      opt.solver = 'allreduce'
   end
   init_dlcomm_related(opt, parameters) -- the dlcomm code is seperated on 2018-01-24
end


-- Wei's addition, 2017-08-12, run my cpu version optim.sgd 
function Trainer:run_test_mysgd()
   self.cpyTimer:reset()
   self.cpu_parameters:copy(self.params)
   self.cpu_gradParameters:copy(self.gradParams)
   self.cpyTotalTime = self.cpyTotalTime + self.cpyTimer:time().real
   self.sgdTimer:reset()
   dlcomm.optim_sgd(self.cpu_parameters, self.cpu_gradParameters)
   self.sgdTotalTime = self.sgdTotalTime + self.sgdTimer:time().real
   self.cpyTimer:reset()
   self.params:copy(self.cpu_parameters)
   self.cpyTotalTime = self.cpyTotalTime + self.cpyTimer:time().real
end
-- End of Wei's addition, 2017-08-12

-- Wei's addition ---
local trainTimer = torch.Timer()
_loss=0
_lossQuantity=0
_batchesProcessed = -1
-- Wei's addition


function Trainer:train(epoch, dataloader)
   -- Wei's addition
   _loss =0
   _lossQuantity=0
   trainTimer:reset()
   _batchesProcessed = -1
   -- Wei's addition 

   -- Trains the model for a single epoch
   _lr = self:learningRate(epoch)
   if(rank == 0) then
      print('Epoch ' .. epoch .. ' using lr ' .. _lr)
   end
   self.optimState.learningRate = _lr

   -- Wei's addition
   if(self.opt.test_mysgd or self.opt.solver =='asyncp2padv') then
      dlcomm.optim_sgd_set_lr(self.optimState.learningRate)
      if(self.opt.test_mysgd) then
	 self.cpyTotalTime = 0
	 self.sgdTotalTime = 0
      end
   end
   local timer = torch.Timer()
   local dataTimer = torch.Timer()
   -- Wei's addition 

   local function feval()
      return self.criterion.output, self.gradParams
   end

   local trainSize = dataloader:size()
   local top1Sum, top5Sum, lossSum = 0.0, 0.0, 0.0
   local N = 0

   print('=> Training epoch # ' .. epoch)
   print('train size ' .. trainSize)
   -- set the batch norm to training mode
   self.model:training()
   for n, sample in dataloader:run() do
      if(self.opt.sleep ~= 0 ) then
	 if(rank == 1) then
	    sys.sleep(self.opt.sleep)
	 end
      end
      -- Wei's addition, *loop termination* --
      _batchesProcessed = _batchesProcessed + 1
      if(self.opt.solver == 'allreduce' or
         self.opt.solver == 'syncp2p' or
         self.opt.solver ==  'syncp2padv') then
	 if(_batchesProcessed > (self.opt.sample_num/self.opt.batchSize/world_size) ) then
	    dataloader:synchronize()
	  
	    if(self.opt.s2a > 0 and self.opt.s2a == epoch) then
	       print('s2a occurred')
	       --self.opt.s2a = 0 -- a hack that makes sure the s2a won't pick up again
	       self.opt.solver = solver_type -- a hack that rollsback the original solver type
	       init_dlcomm_related(self.opt, self.params)
	    end
	    break
	 end
      elseif(self.opt.solver == 'asyncp2p') then
	 if(dlcomm.asyncp2p_get_epoch()+self.opt.s2a ~= epoch) then
	    dataloader:synchronize()
	   break   
	end
      elseif(self.opt.solver =="asyncp2padv") then
	 if(dlcomm.asyncp2padv_get_epoch()+self.opt.s2a ~= epoch) then
	    dataloader:synchronize()
	    break
	 end
      else
	 print('solver type is ', self.opt.solver)
	 assert(false)
      end
      -- end of Wei's addition --

      local dataTime = dataTimer:time().real

      -- Wei's addition *pull weights* --
      if(self.opt.solver == 'allreduce'or
         self.opt.solver == 'syncp2p' or
	 self.opt.solver == 'asyncp2p') then
	 -- do nothing
      elseif(self.opt.solver == 'syncp2padv') then
	 dlcomm.syncp2padv_push_weights(self.params) -- note this is because of the coding structure that here is push_weights, TODO, we can fix it better
      elseif(self.opt.solver == 'asyncp2padv') then
	 dlcomm.asyncp2padv_pull_weights(self.params)
	 --if(_batchesProcssed > 1) then
	    optim.wei_sgd(self.gradParams, self.params, self.optimState) -- keep it consistent w/ asyncp2p
	 --end
      end
      -- end of Wei's addition --
      

      -- Copy input and target to the GPU
      self:copyInputs(sample)

      local output = self.model:forward(self.input):float()
      local batchSize = output:size(1)
      local loss = self.criterion:forward(self.model.output, self.target)
      _loss = _loss + loss
      _lossQuantity = _lossQuantity + 1
      self.model:zeroGradParameters()
      self.criterion:backward(self.model.output, self.target)
      
      self.model:backward(self.input, self.criterion.gradInput)

      --- after gradients calculation, *pull weights* --------
      if(self.opt.solver == 'allreduce') then
	 dlcomm.allreduce(self.gradParams, self.gradParams:size()[1])
	 self.gradParams:div(world_size)
      elseif(self.opt.solver == 'syncp2p') then
	 -- do nothing
      elseif(self.opt.solver == 'syncp2padv') then
	 dlcomm.syncp2padv_pull_weights(self.params)
	 self.params:div(3)
      elseif(self.opt.solver == 'asyncp2p') then
	 
	 dlcomm.asyncp2p_pull_weights(self.params)
	 
      elseif(self.opt.solver == 'asyncp2padv') then
	 --dlcomm.asyncp2padv_push_gradients(self.gradParams)
      elseif(self.opt.test_mysgd) then
	 self:run_test_mysgd()
      end
      -- end of after gradients calculation *pull weights*------------
      
      -- Wei's addition , *apply updates* ---
      if(self.opt.solver == 'single' or 
	 self.opt.solver == 'allreduce' or
         self.opt.solver == 'syncp2p' or 
         self.opt.solver == 'syncp2padv' or 
         self.opt.solver == 'asyncp2p') then
	 optim.sgd(feval, self.params, self.optimState)
      end
      -- end of Wei's addition, *apply updates*

      -- Wei's addition, *push weights/gradients* --
      if(self.opt.solver == 'allreduce') then
	 -- do nothing
      elseif(self.opt.solver == 'syncp2p') then
	 for _i=1, self.opt.synccnt do
	    dlcomm.syncp2p_push_pull_weights(self.params)
	    self.params:div(3)
	 end
      elseif(self.opt.solver == 'syncp2padv') then
	 -- do nothing
	 
      elseif(self.opt.solver == 'asyncp2p') then
	 
	 dlcomm.asyncp2p_push_weights(self.params)
	 
      elseif(self.opt.solver == 'asyncp2padv') then
	 cutorch.synchronize()
	 dlcomm.asyncp2padv_push_gradients(self.gradParams)
      end

      -- end of Wei's addition, *push weights/gradients* --

      local top1, top5 = self:computeScore(output, sample.target, 1)
      top1Sum = top1Sum + top1*batchSize
      top5Sum = top5Sum + top5*batchSize
      lossSum = lossSum + loss*batchSize
      N = N + batchSize
      
      if(not self.opt.perf) then
	 print((' | Epoch: [%d][%d/%d]    Time %.3f  Data %.3f  Err %1.4f  top1 %7.3f  top5 %7.3f'):format(
		  epoch, n, trainSize, timer:time().real, dataTime, loss, top1, top5))
      end
      -- check that the storage didn't get changed due to an unfortunate getParameters call
      assert(self.params:storage() == self.model:parameters()[1]:storage())

      timer:reset()
      dataTimer:reset()
   end
   if(rank == 0) then -- 2018-01-22, every rank prints the loss
      print( ('[Wei] train_per_epoch: %.4f s, loss %.4f '):format(trainTimer:time().real, _loss/_lossQuantity))
   end
   if(self.opt.test_mysgd) then
      print( ('[Wei] train_per_epoch cp : %.4f s, sgd %.4f '):format(self.cpyTotalTime, self.sgdTotalTime))
   end
   return top1Sum / N, top5Sum / N, lossSum / N
end

function Trainer:test(epoch, dataloader)
   -- Computes the top-1 and top-5 err on the validation set

   local timer = torch.Timer()
   local dataTimer = torch.Timer()
   local size = dataloader:size()

   local nCrops = self.opt.tenCrop and 10 or 1
   local top1Sum, top5Sum = 0.0, 0.0
   local N = 0

   self.model:evaluate()
   for n, sample in dataloader:run() do
      local dataTime = dataTimer:time().real

      -- Copy input and target to the GPU
      self:copyInputs(sample)

      local output = self.model:forward(self.input):float()
      local batchSize = output:size(1) / nCrops
      local loss = self.criterion:forward(self.model.output, self.target)

      local top1, top5 = self:computeScore(output, sample.target, nCrops)
      top1Sum = top1Sum + top1*batchSize
      top5Sum = top5Sum + top5*batchSize
      N = N + batchSize
      if(not self.opt.perf) then
	 print((' | Test: [%d][%d/%d]    Time %.3f  Data %.3f  top1 %7.3f (%7.3f)  top5 %7.3f (%7.3f)'):format(
		  epoch, n, size, timer:time().real, dataTime, top1, top1Sum / N, top5, top5Sum / N))
      end
      timer:reset()
      dataTimer:reset()
   end
   self.model:training()

   print((' * Finished epoch # %d     top1: %7.3f  top5: %7.3f\n'):format(
      epoch, top1Sum / N, top5Sum / N))

   return top1Sum / N, top5Sum / N
end

function Trainer:computeScore(output, target, nCrops)
   if nCrops > 1 then
      -- Sum over crops
      output = output:view(output:size(1) / nCrops, nCrops, output:size(2))
         --:exp()
         :sum(2):squeeze(2)
   end

   -- Coputes the top1 and top5 error rate
   local batchSize = output:size(1)

   local _ , predictions = output:float():topk(5, 2, true, true) -- descending

   -- Find which predictions match the target
   local correct = predictions:eq(
      target:long():view(batchSize, 1):expandAs(predictions))

   -- Top-1 score
   local top1 = 1.0 - (correct:narrow(2, 1, 1):sum() / batchSize)

   -- Top-5 score, if there are at least 5 classes
   local len = math.min(5, correct:size(2))
   local top5 = 1.0 - (correct:narrow(2, 1, len):sum() / batchSize)

   return top1 * 100, top5 * 100
end

local function getCudaTensorType(tensorType)
  if tensorType == 'torch.CudaHalfTensor' then
     return cutorch.createCudaHostHalfTensor()
  elseif tensorType == 'torch.CudaDoubleTensor' then
    return cutorch.createCudaHostDoubleTensor()
  else
     return cutorch.createCudaHostTensor()
  end
end

function Trainer:copyInputs(sample)
   -- Copies the input to a CUDA tensor, if using 1 GPU, or to pinned memory,
   -- if using DataParallelTable. The target is always copied to a CUDA tensor
   self.input = self.input or (self.opt.nGPU == 1
      and torch[self.opt.tensorType:match('torch.(%a+)')]()
      or getCudaTensorType(self.opt.tensorType))
   self.target = self.target or (torch.CudaLongTensor and torch.CudaLongTensor())
   self.input:resize(sample.input:size()):copy(sample.input)
   self.target:resize(sample.target:size()):copy(sample.target)
end

function Trainer:learningRate(epoch)
   -- Training schedule
   local decay = 0
   if self.opt.dataset == 'imagenet' then
      decay = math.floor((epoch - 1) / 30)
   elseif self.opt.dataset == 'cifar10' then
      decay = epoch >= 122 and 2 or epoch >= 81 and 1 or 0
   elseif self.opt.dataset == 'cifar100' then
      decay = epoch >= 122 and 2 or epoch >= 81 and 1 or 0
   end

   -- Wei's additino 2018-01-26
   lr_scaling = 1.0
   -- if(self.opt.dataset == 'imagenet') then
   --    k = math.ceil(world_size / 8)
   --    if(epoch > 5) then
   -- 	 lr_scaling = k
   -- 	 if(epoch >=91) then
   -- 	    decay = 2 -- fix decay to be 2
   -- 	    if(epoch <= 100) then
   -- 	       lr_scaling = lr_scaling / 2
   -- 	    elseif(epoch <=110) then
   -- 	       lr_scaling = lr_scaling / 4
   -- 	    else
   -- 	       lr_scaling = lr_scaling / 8
   -- 	    end
   -- 	 end
   --    else
   -- 	 lr_scaling = 1+(k-1)/5*(epoch-1)
   --    end
	 
   -- end
   
   if(self.opt.dataset == 'imagenet') then
      decay = math.floor((epoch - 1) / 25)
      --decay = math.floor((epoch - 1) / 30)
      k = math.ceil(world_size / 8)
      if(epoch > 5) then
	 lr_scaling = k
	 
	 if(epoch >=51) then
	    decay = 2 -- fix decay to be 2
	    if(epoch <= 70) then -- e51-e70
	       lr_scaling = lr_scaling / 1
	    elseif(epoch <=80) then -- e71-e80
	       lr_scaling = lr_scaling / 2
	    elseif(epoch <=88) then -- e81-e88
	       lr_scaling = lr_scaling / 4
	    else  -- e89-e90
	       lr_scaling = lr_scaling / 8
	    end
	 end
      else
	 lr_scaling = 1+(k-1)/5*(epoch-1)
      end
	 
   end
   -- Wei's addition 2018-01-26
   return self.opt.LR * math.pow(0.1, decay)*lr_scaling
end

return M.Trainer
