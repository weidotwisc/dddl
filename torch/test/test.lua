require 'dlcomm'
--require 'cutorch'
require 'optim'
require 'paths'
--require 'mysgd'
torch.setdefaulttensortype('torch.FloatTensor')
function testAllReduce()
   print("test allreduce")
--torch.setdefaulttensortype('torch.FloatTensor')
--x=torch.ones(1,5):cuda()
--dlcomm.init()
--dlcomm.allreduce(x,5)
--print(x)
--dlcomm.finalize()
end

function testSGD()
-- cifar.vgg hyper parameters
   lr=1
   lrd=1e-7
   mom=0.9
   damp=0.9
   wd=0.0005
   --lrd=0
   --mom=0.9
   --damp=0.9
   --wd=0.0005
optimState = {
   learningRate = lr,
   weightDecay = wd,
   momentum = mom,
   learningRateDecay = lrd,
}
local parameters
local gradParam
local feval = function(x)
   if not gradParam then
      gradParam = torch.ones(x:size())/1000
   else
      gradParam:copy(x/1000)
   end
   return 0,gradParam
end

-- step1 get optim.sgd result
parameters=torch.ones(opt.testParamElmCnt)
--parameters=torch.rand(opt.testParamElmCnt)
dlcommParameters=parameters:clone()
optimState = {
   learningRate = lr,
   weightDecay = wd,
   momentum = mom,
   learningRateDecay = lrd,
}
for i=1,opt.testIter do
   optim.sgd(feval, parameters, optimState)
end

print(parameters)


-- step2 get dlcomm result
gradParam=nil
optimState = nil
optimState = {
   learningRate = lr,
   weightDecay = wd,
   momentum = mom,
   learningRateDecay = lrd,
}
dlcomm.optim_sgd_init(dlcommParameters:size()[1])
dlcomm.optim_sgd_set_lr(lr)
dlcomm.optim_sgd_set_wd(wd)
dlcomm.optim_sgd_set_mom(mom)
dlcomm.optim_sgd_set_lrd(lrd)
dlcomm.optim_sgd_set_damp(damp)
dlcomm.optim_sgd_print()
--print("optimState.evalCounter ", optimState.evalCounter)
for i=1,opt.testIter do
   feval(dlcommParameters)
   dlcomm.optim_sgd(dlcommParameters, gradParam)
end

print(dlcommParameters)
print(parameters-dlcommParameters)
print("optim.sgd and dlcomm.sgd equal? ", torch.all(torch.eq(parameters, dlcommParameters)))

end -- end of testSGD()

local opts = paths.dofile('opts.lua')

opt = opts.parse(arg)

if(opt.testType=="allreduce") then
   testAllReduce()
elseif(opt.testType=="sgd") then
   testSGD()
else 
   print("unknown testType ", opts.testType) 
end
