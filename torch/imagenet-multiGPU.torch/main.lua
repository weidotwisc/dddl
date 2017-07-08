--
--  Copyright (c) 2014, Facebook, Inc.
--  All rights reserved.
--
--  This source code is licensed under the BSD-style license found in the
--  LICENSE file in the root directory of this source tree. An additional grant
--  of patent rights can be found in the PATENTS file in the same directory.
--
require 'torch'
require 'cutorch'
require 'paths'
require 'xlua'
require 'optim'
require 'nn'
require 'dlcomm'
torch.setdefaulttensortype('torch.FloatTensor')

local opts = paths.dofile('opts.lua')

opt = opts.parse(arg)
--- dlcomm added on 2017-07-08 
dlcomm.init_mt()
rank = dlcomm.get_rank()
world_size = dlcomm.get_world_size();
gpuID = rank%4 + 1 -- assume we always have 4 GPUs on a server
print('GPUID ', gpuID)
cutorch.setDevice(gpuID) 
-- dlcomm added on 2017-07-08

nClasses = opt.nClasses
--torch.manualSeed(opt.manualSeed)
--cutorch.manualSeedAll(opt.manualSeed)
torch.manualSeed(rank)
--cutorch.manualSeedAll(rank)
paths.dofile('util.lua')
paths.dofile('model.lua')
opt.imageSize = model.imageSize or opt.imageSize
opt.imageCrop = model.imageCrop or opt.imageCrop

print(opt)



print('Saving everything to: ' .. opt.save)
os.execute('mkdir -p ' .. opt.save)

paths.dofile('data.lua')
paths.dofile('train.lua')
paths.dofile('test.lua')

epoch = opt.epochNumber

for i=1,opt.nEpochs do
   train()
   if(i%opt.test_step==0) then
     test()
   end
   epoch = epoch + 1
end
