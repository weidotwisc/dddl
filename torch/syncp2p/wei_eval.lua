require 'xlua'
require 'optim'
require 'nn'
require 'dlcomm'
require 'cutorch'
require 'cunn'
require 'cudnn'
dofile './provider.lua'
local c = require 'trepl.colorize'
provider = torch.load 'provider.t7'
provider.trainData.data = provider.trainData.data:float()
provider.testData.data = provider.testData.data:float()
confusion = optim.ConfusionMatrix(10)

function test()
   local model = torch.load('/mnt/nfs/nfsshare/user_homes/weiz/dlcomm/torch/syncp2p/bikinie/2017-06-22-16:44:48/logs/vgg/model.net.r6')
   -- disable flips, dropouts and batch normalization
  model:evaluate()
  print(c.blue '==>'.." testing")
  local bs = 125
  for i=1,provider.testData.data:size(1),bs do
     local outputs = model:forward(provider.testData.data:narrow(1,i,bs):cuda())
    confusion:batchAdd(outputs, provider.testData.labels:narrow(1,i,bs))
  end

  confusion:updateValids()
  print('Test accuracy:', confusion.totalValid * 100)
  
    confusion:zero()
end

test()
