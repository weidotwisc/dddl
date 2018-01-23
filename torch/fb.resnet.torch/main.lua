--
--  Copyright (c) 2016, Facebook, Inc.
--  All rights reserved.
--
--  This source code is licensed under the BSD-style license found in the
--  LICENSE file in the root directory of this source tree. An additional grant
--  of patent rights can be found in the PATENTS file in the same directory.
--
require 'torch'
require 'paths'
require 'optim'
require 'nn'
require 'dlcomm'
require 'cutorch'
-- we don't  change this to the 'correct' type (e.g. HalfTensor), because math
-- isn't supported on that type.  Type conversion later will handle having
-- the correct type.
torch.setdefaulttensortype('torch.FloatTensor')
torch.setnumthreads(1)
local opts = require 'opts'
local opt = opts.parse(arg)

-- Wei's stuff , initialize mpi stuff at the very beginning
rank=0
world_size=1
gpuID=1
if(opt.solver ~="single") then
   dlcomm.init_mt()
   rank = dlcomm.get_rank()
   world_size = dlcomm.get_world_size();
   gpuID = rank%(opt.gpu_per_node) + 1 
   print('GPUID ', gpuID)
   cutorch.setDevice(gpuID) 
   torch.manualSeed(rank)
   cutorch.manualSeed(rank)
   math.randomseed(rank)
   opt.manualSeed = rank -- 2018-01-22, dataloader is going to use opt.manualSeed
else
   torch.manualSeed(opt.manualSeed)
   cutorch.manualSeedAll(opt.manualSeed)
end
local DataLoader = require 'dataloader'
local models = require 'models/init'
local Trainer = require 'train'

local checkpoints = require 'checkpoints'

-- end of Wei's stuff, inialize mpi stuff at the very begining 
-- Load previous checkpoint, if it exists
local checkpoint, optimState = checkpoints.latest(opt)

-- Create model
local model, criterion = models.setup(opt, checkpoint)

-- Data loading
local trainLoader, valLoader = DataLoader.create(opt)

-- The trainer handles the training loop and evaluation on validation set
local trainer = Trainer(model, criterion, opt, optimState)

if opt.testOnly then
   local top1Err, top5Err = trainer:test(0, valLoader)
   print(string.format(' * Results top1: %6.3f  top5: %6.3f', top1Err, top5Err))
   return
end

local startEpoch = checkpoint and checkpoint.epoch + 1 or opt.epochNumber
local bestTop1 = math.huge
local bestTop5 = math.huge
for epoch = startEpoch, opt.nEpochs do
   -- Train for a single epoch
   local trainTop1, trainTop5, trainLoss = trainer:train(epoch, trainLoader)

   -- Run model on validation set
   if((epoch%opt.test_step)==0) then
      local testTop1, testTop5 = trainer:test(epoch, valLoader)

      local bestModel = false
      if testTop1 < bestTop1 then
	 bestModel = true
	 bestTop1 = testTop1
	 bestTop5 = testTop5
	 print(' * Best model ', testTop1, testTop5)
      end
      
      if(opt.chktFlag) then
	 checkpoints.save(epoch, model, trainer.optimState, bestModel, opt)
      end
   end
end

print(string.format(' * Finished top1: %6.3f  top5: %6.3f', bestTop1, bestTop5))
if(opt.solver ~="single") then
   dlcomm.finalize()
end
