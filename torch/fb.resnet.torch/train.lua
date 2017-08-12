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
require 'dlcomm'
local optim = require 'optim'
local M = {}
local Trainer = torch.class('resnet.Trainer', M)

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
   print(opt.dataset,'res-',opt.depth, ' params size: ', parameters:size()[1])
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
      dlcomm.init_mt()
      self.rank = dlcomm.get_rank()
      self.world_size = dlcomm.get_world_size();
      self.gpuID = rank%(opt.gpu_per_node) + 1 
      print('GPUID ', self.gpuID)
      cutorch.setDevice(self.gpuID) 
      torch.manualSeed(self.rank)
      cutorch.manualSeed(self.rank)
      math.randomseed(self.rank)
      
      if(opt.solver == "syncp2p") then
	 dlcomm.syncp2p_init(parameters:size()[1])
      elseif(opt.solver == "syncp2padv") then
	 dlcomm.syncp2padv_init(parameters:size()[1])
      elseif(opt.solver == "asyncp2p") then
	 dlcomm.asyncp2p_init(parameters:size()[1])
	 dlcomm.asyncp2p_set_minibatch_per_epoch(opt.sample_num/opt.batchSize)
      elseif(opt.solver == "asyncp2padv") then
	 dlcomm.asyncp2padv_init(parameters:size()[1])
	 dlcomm.asyncp2padv_set_minibatch_per_epoch(opt.sample_num/opt.batchSize)
      end
      dlcomm.bcast(parameters, parameters:size()[1])
      if(opt.solver == "asyncp2p" ) then
	 dlcomm.asyncp2p_init_wbuf(parameters)
      end
      if(opt.solver == "asyncp2padv") then
	 dlcomm.asyncp2padv_init_wbuf(parameters)
      end
   end
   --- added by Wei 2017-08-12

end
local trainTimer = torch.Timer()
_loss=0
_lossQuantity=0
function Trainer:train(epoch, dataloader)
   _loss =0
   _lossQuantity=0
   trainTimer:reset()
   -- Trains the model for a single epoch
   self.optimState.learningRate = self:learningRate(epoch)
   if(self.opt.test_mysgd or self.opt.solver =='asyncp2padv') then
      dlcomm.optim_sgd_set_lr(self.optimState.learningRate)
      if(self.opt.test_mysgd) then
	 self.cpyTotalTime = 0
	 self.sgdTotalTime = 0
      end
   end
   local timer = torch.Timer()
   local dataTimer = torch.Timer()

   local function feval()
      return self.criterion.output, self.gradParams
   end

   local trainSize = dataloader:size()
   local top1Sum, top5Sum, lossSum = 0.0, 0.0, 0.0
   local N = 0

   print('=> Training epoch # ' .. epoch)
   -- set the batch norm to training mode
   self.model:training()
   for n, sample in dataloader:run() do
      local dataTime = dataTimer:time().real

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

      if(self.opt.test_mysgd) then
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
      elseif(self.solver == 'asyncp2padv') then
	 -- TODO
      else
	 optim.sgd(feval, self.params, self.optimState)
      end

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
   print( ('[Wei] train_per_epoch: %.4f s, loss %.4f '):format(trainTimer:time().real, _loss/_lossQuantity))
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
   return self.opt.LR * math.pow(0.1, decay)
end

return M.Trainer
