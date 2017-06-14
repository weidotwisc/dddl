require 'dlcomm'
require 'cutorch'
torch.setdefaulttensortype('torch.FloatTensor')
x=torch.ones(1,5):cuda()
dlcomm.init()
dlcomm.allreduce(x,5)
print(x)
dlcomm.finalize()

