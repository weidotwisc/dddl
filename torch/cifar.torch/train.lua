require 'xlua'
require 'optim'
require 'nn'
require 'dlcomm'
require 'wei_sgd'
require 'cutorch'
dofile './provider.lua'
local c = require 'trepl.colorize'

opt = lapp[[
   -s,--save                  (default "logs")      subdirectory to save logs
   -b,--batchSize             (default 128)          batch size
   -r,--learningRate          (default 1)        learning rate
   --learningRateDecay        (default 1e-7)      learning rate decay
   --weightDecay              (default 0.0005)      weightDecay
   -m,--momentum              (default 0.9)         momentum
   --epoch_step               (default 25)          epoch step
   --model                    (default vgg_bn_drop)     model name
   --max_epoch                (default 300)           maximum number of iterations
   --backend                  (default cudnn)            backend
   --type                     (default cuda)          cuda/float/cl
   --solver                   (default "syncp2p")     type of solvers syncp2p|syncp2padv|asyncp2p|asyncp2padv|allreduce
   --synccnt                  (default 1)             numbers of avg weights for syncp2p
   --test_step                (default 1)             how often to test
   --sample_num               (default 50000)         how many training samples
   --gpu_per_node             (default 4)             how many gpus on one node
   --extraLines               (default 0)             the extra number of lines used in AsyncP2PAdv
]]

print(opt)

dlcomm.init_mt()
rank = dlcomm.get_rank()
world_size = dlcomm.get_world_size();
gpuID = rank%(opt.gpu_per_node) + 1 
print('GPUID ', gpuID)
cutorch.setDevice(gpuID) 
torch.manualSeed(rank)
cutorch.manualSeed(rank)
math.randomseed(rank)

do -- data augmentation module
  local BatchFlip,parent = torch.class('nn.BatchFlip', 'nn.Module')

  function BatchFlip:__init()
    parent.__init(self)
    self.train = true
  end

  function BatchFlip:updateOutput(input)
    if self.train then
      local bs = input:size(1)
      local flip_mask = torch.randperm(bs):le(bs/2)
      for i=1,input:size(1) do
        if flip_mask[i] == 1 then image.hflip(input[i], input[i]) end
      end
    end
    self.output:set(input)
    return self.output
  end
end

local function cast(t)
   if opt.type == 'cuda' then
      require 'cunn'
      return t:cuda()
   elseif opt.type == 'float' then
      return t:float()
   elseif opt.type == 'cl' then
      require 'clnn'
      return t:cl()
   else
      error('Unknown type '..opt.type)
   end
end

print(c.blue '==>' ..' configuring model')
local model = nn.Sequential()
model:add(nn.BatchFlip():float())
model:add(cast(nn.Copy('torch.FloatTensor', torch.type(cast(torch.Tensor())))))
model:add(cast(dofile('models/'..opt.model..'.lua')))
model:get(2).updateGradInput = function(input) return end

if opt.backend == 'cudnn' then
   require 'cudnn'
   cudnn.benchmark=true
   cudnn.convert(model:get(3), cudnn)
end

print(model)

print(c.blue '==>' ..' loading data')
provider = torch.load 'provider.t7'
provider.trainData.data = provider.trainData.data:float()
provider.testData.data = provider.testData.data:float()

confusion = optim.ConfusionMatrix(10)

print('Will save at '..opt.save)
paths.mkdir(opt.save)
testLogger = optim.Logger(paths.concat(opt.save, 'test.log'))
testLogger:setNames{'% mean class accuracy (train set)', '% mean class accuracy (test set)'}
testLogger.showPlot = false

parameters,gradParameters = model:getParameters()
gradParameters:zero()
--- added on 2017-06-16
if(opt.solver == "syncp2p") then
   dlcomm.syncp2p_init(parameters:size()[1])
elseif(opt.solver == "syncp2padv") then
   dlcomm.syncp2padv_init(parameters:size()[1])
elseif(opt.solver == "asyncp2p") then
   dlcomm.asyncp2p_init(parameters:size()[1])
   dlcomm.asyncp2p_set_minibatch_per_epoch(opt.sample_num/opt.batchSize)
   dlcomm.asyncp2p_set_total_epochs(opt.max_epoch)
elseif(opt.solver == "asyncp2padv") then
   dlcomm.asyncp2padv_init(parameters:size()[1], opt.extraLines)
   dlcomm.asyncp2padv_set_minibatch_per_epoch(opt.sample_num/opt.batchSize)
   dlcomm.asyncp2padv_set_total_epochs(opt.max_epoch) -- added on 2017-12-20, forgetting to add this one will hang the logMiniBatch() method
end

if(opt.solver == "allreduce" or opt.solver == "syncp2p") then
   dlcomm.bcast(parameters, parameters:size()[1]) -- 2018-01-23 async case, we dont start w/ the same weights, that seems to give better convergence.
   --dlcomm.allreduce(parameters, parameters:size()[1])
   --parameters:div(world_size)
end
if(opt.solver == "asyncp2p" ) then
   dlcomm.asyncp2p_init_wbuf(parameters)
end
if(opt.solver == "asyncp2padv") then
   dlcomm.asyncp2padv_init_wbuf(parameters)
end
--- end of added on 2017-06-16

print(c.blue'==>' ..' setting criterion')
criterion = cast(nn.CrossEntropyCriterion())


print(c.blue'==>' ..' configuring optimizer')
optimState = {
  learningRate = opt.learningRate,
  weightDecay = opt.weightDecay,
  momentum = opt.momentum,
  learningRateDecay = opt.learningRateDecay,
}

if(opt.solver == "asyncp2padv") then
   dlcomm.optim_sgd_set_lr(opt.learningRate)
   dlcomm.optim_sgd_set_wd(opt.weightDecay)
   dlcomm.optim_sgd_set_mom(opt.momentum)
   dlcomm.optim_sgd_set_lrd(opt.learningRateDecay)
   dlcomm.optim_sgd_set_damp(opt.momentum) -- hack, 2017-08-01 set damp as mom
   dlcomm.optim_sgd_init(parameters:size()[1])
end

loss = 0
lossQuantity=0

--epoch=0
function train()
  model:training()
  epoch = epoch or 1

  -- drop learning rate every "epoch_step" epochs
  if epoch % opt.epoch_step == 0 then 
     optimState.learningRate = optimState.learningRate/2 
     if(opt.solver == "asyncp2padv") then
	dlcomm.optim_sgd_set_lr(optimState.learningRate)
     end
  end
  
  --print(c.blue '==>'.." online epoch # " .. epoch .. ' [batchSize = ' .. opt.batchSize .. ']')

  local targets = cast(torch.FloatTensor(opt.batchSize))
  local indices = torch.randperm(provider.trainData.data:size(1)):long():split(opt.batchSize)
  -- remove last element so that all the batches have equal size
  indices[#indices] = nil

  local tic = torch.tic()
  for t,v in ipairs(indices) do
     -- added on 2017-06-16
     if(opt.solver == "asyncp2p") then
	if(dlcomm.asyncp2p_get_epoch() ~= epoch) then
	   break   
	end
     elseif(opt.solver =="asyncp2padv") then
	if(dlcomm.asyncp2padv_get_epoch() ~= epoch) then
	   
	   break
	end
     else -- syncp2p
	if(t > #indices / world_size) then
	   
	   break
	end
     end
     --print("learner ", rank, " is about to process ", t, "-th batch")
     if(opt.solver=="syncp2padv") then
	dlcomm.syncp2padv_push_weights(parameters)
     end
     -- end of added on 2017-06-16
    --xlua.progress(t, #indices/world_size)

    local inputs = provider.trainData.data:index(1,v)
    targets:copy(provider.trainData.labels:index(1,v))

    local feval = function(x)
      if x ~= parameters then parameters:copy(x) end
      gradParameters:zero()
      
      local outputs = model:forward(inputs)
      local f = criterion:forward(outputs, targets)
      loss = loss + f
      lossQuantity = lossQuantity + 1
      local df_do = criterion:backward(outputs, targets)
      model:backward(inputs, df_do)
      confusion:batchAdd(outputs, targets)
      --- 2017-06-24 ---
      if(opt.solver == "asyncp2p") then
    
	 dlcomm.asyncp2p_pull_weights(parameters)
	 
      elseif(opt.solver == "syncp2padv") then
	 dlcomm.syncp2padv_pull_weights(parameters)
	 parameters:div(3)
      elseif(opt.solver == "allreduce") then
	 dlcomm.allreduce(gradParameters, gradParameters:size()[1])
	 gradParameters:div(world_size)
      elseif(opt.solver == "asyncp2padv") then
	 cutorch.synchronize()
	 dlcomm.asyncp2padv_push_gradients(gradParameters) -- push gradients
	 --print("asyncp2padv pushed one gradients, r", rank)
      end
      -- 2017-06-24 ---
      
      
      
      return f,gradParameters
    end
    -- 2017-07-19 asyncp2padv pullw weihgts
    if(opt.solver == "asyncp2padv") then
       dlcomm.asyncp2padv_pull_weights(parameters)
       optim.wei_sgd(gradParameters, parameters, optimState) -- update it 2017-08-10, so that asyncp2padv is the same as asyncp2p
    end
    -- end of 2017-07-19
    if(opt.solver == "asyncp2padv") then
       feval(parameters)
       --optim.sgd(feval, parameters, optimState)
    else
       optim.sgd(feval, parameters, optimState)
    end
    
    
    
    --print("finish sgd for one batch")
    -- added on 2017-06-16
    if(opt.solver == "syncp2p") then
       -- FIXME: Xiangru: the gradient applied should have lr*3 to complement this averaging.
       for i=1,opt.synccnt do
       dlcomm.syncp2p_push_pull_weights(parameters)
       parameters:div(3)
       end
    elseif(opt.solver == "asyncp2p") then
       --print("learner ", rank, " is about to push weights ")
       dlcomm.asyncp2p_push_weights(parameters)
       --print("learner ", rank, "finished pushing weights ")
    end
    -- end of added on 2017-06-16
  end

  confusion:updateValids()
  --print(('Train accuracy: '..c.cyan'%.2f'..' %%\t time: %.2f s'):format(
--        confusion.totalValid * 100, torch.toc(tic)))
  if(rank == 0) then
  print(('Train accuracy: %.2f.. %%\t time: %.2f s'):format(
        confusion.totalValid * 100, torch.toc(tic)))
  end
  train_acc = confusion.totalValid * 100
  if(rank == 0) then
     print("\n rank",rank, " avg loss for  1 epoch = " , tostring(loss/lossQuantity) )
  end
  loss=0
  lossQuantity=0
  confusion:zero()
  epoch = epoch + 1
end


function test()
  -- disable flips, dropouts and batch normalization
  model:evaluate()
  print(c.blue '==>'.." testing")
  local bs = 125
  for i=1,provider.testData.data:size(1),bs do
    local outputs = model:forward(provider.testData.data:narrow(1,i,bs))
    confusion:batchAdd(outputs, provider.testData.labels:narrow(1,i,bs))
  end

  confusion:updateValids()
  print('Test accuracy:', confusion.totalValid * 100)
  
  --if testLogger then
  if false then -- 2017-06-16 not logging test yet
    paths.mkdir(opt.save)
    testLogger:add{train_acc, confusion.totalValid * 100}
    testLogger:style{'-','-'}
    testLogger:plot()

    if paths.filep(opt.save..'/test.log.eps') then
      local base64im
      do
        os.execute(('convert -density 200 %s/test.log.eps %s/test.png'):format(opt.save,opt.save))
        os.execute(('openssl base64 -in %s/test.png -out %s/test.base64'):format(opt.save,opt.save))
        local f = io.open(opt.save..'/test.base64')
        if f then base64im = f:read'*all' end
      end

      local file = io.open(opt.save..'/report.html','w')
      file:write(([[
      <!DOCTYPE html>
      <html>
      <body>
      <title>%s - %s</title>
      <img src="data:image/png;base64,%s">
      <h4>optimState:</h4>
      <table>
      ]]):format(opt.save,epoch,base64im))
      for k,v in pairs(optimState) do
        if torch.type(v) == 'number' then
          file:write('<tr><td>'..k..'</td><td>'..v..'</td></tr>\n')
        end
      end
      file:write'</table><pre>\n'
      file:write(tostring(confusion)..'\n')
      file:write(tostring(model)..'\n')
      file:write'</pre></body></html>'
      file:close()
    end
  end

  -- save model every 50 epochs
  print("wei epoch: ", epoch)
  if epoch == opt.max_epoch then -- only test called in the last epoch
    local filename = paths.concat(opt.save, 'model.net.r'..rank)
    print('==> saving model to '..filename)
    torch.save(filename, model:get(3):clearState())
  end

  confusion:zero()
end


for i=1,opt.max_epoch do
  train()
  if(i%opt.test_step==0) then
     test()
  end
end
dlcomm.finalize()


