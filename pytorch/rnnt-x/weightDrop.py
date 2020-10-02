import numpy as np
import torch
import torch.nn as nn
from collections import OrderedDict
#from . myLSTM import *

# TODO configurable version...

# rename the given list of parameters to _raw
# during forward assign to the original parameter a weight tensor with dropout
# call on the module which has the weights attribute(s), hierarchical modules are not handled
# designed and tested with RNNBase where initialization (reset_parameters) is called in __init__

# Remark: during forward it register in the corresponding module a tensor to mimic the original weight matrix this corresponds to a "buffer" in pytorch module definitions
#         what happens in distributed training??? Usuallsy parallel modules have special handling of buffers...

def freezeWeightDrop(module):
    if isinstance(module, WeightDrop):
        #print(module.freeze)
        module.freeze = True
    #else:
        #print(module._get_name(), 'no')

def unFreezeWeightDrop(module):
    if isinstance(module, WeightDrop):
        module.freeze = False
        #print(module.freeze)
    #assert 0
    

class WeightDrop(nn.Module):
    def extra_repr(self):
        return "%s, dropout = %s, draw_mask_prob = %s" % (self.weights, self.dropout, self.draw_mask_prob)
    
    def __init__(self, module, weights, dropout=0.0, draw_mask_prob=1.0):
        super(WeightDrop, self).__init__()
        self.module = module
        self.weights = set(weights)                # best if set()
        self.dropout = dropout
        self.draw_mask_prob = draw_mask_prob
        self.initialized = False
        self.freeze = False

        # Terrible temporary solution to an issue regarding compacting weights re: CUDNN RNN
        # We need to replace flatten_parameters with a nothing function, it must be a function rather than a lambda as otherwise pickling explodes
        # TODO better... more generic?
        # TODO if subclass dependent solution -> check cover other cases... or raise error
        # TODO what else than flatten_parameters is affected???
        if isinstance(self.module, nn.RNNBase):
            def do_nothing(*args, **kwargs):
#                raise NotImplementedError("WeightDrop::do_nothing called through e.f. flatten_parameters()") # e.g. called after cuda() in _apply()
                return
            self.module.flatten_parameters = do_nothing

            if torch.__version__.startswith("1."):
                #print([d.shape for d in self.module._flat_weights])
                # new decorator: _flat_weights: weights from the ordered dict of _parameters -> order is modified if sg gets deleted!
                # _flat_weights is passed to the calculation -> not good for wdrop, see my also my patch, otherwise raw weight will be used
                # to keep order: iterate over saved _param insert the _raw instead of the original if match
                # from pytorch 1.1.0: _flat_weights is fixed: like in my patch it gets list of weights from self.all_weights and not from self._parameters
                # nothing to do, probably even keeping order in _parameters is not necessary anymore
                paramstmp = self.module._parameters
                self.module._parameters = OrderedDict()     # reset the parameters to empty then refill it
                assert self.weights - set(paramstmp.keys()) == set(), "Unknown key"
                # rebuild _parameters with the same order
                for name_w in paramstmp:
                    if name_w in self.weights: # re-register as raw
                        self.module._parameters[name_w+'_raw'] = paramstmp[name_w]
                        setattr(self.module, name_w, paramstmp[name_w].data.clone())          # add original back as _buffer to make distributed happy even if not really a buffer... switch buffer sharing off in DDP
                    else:
                        self.module._parameters[name_w] = paramstmp[name_w]
                #print([d.shape for d in self.module._flat_weights])
                #print(self.module._parameters.keys())
            else:
                for name_w in self.weights:
                    w = getattr(self.module, name_w)
                    assert isinstance(w, nn.Parameter), "weight name %s should be a Parameter() in module" % (name_w)
                    delattr(self.module, name_w)                              # del from _parameters
                    setattr(self.module, name_w + '_raw', w)                  # re-register as _raw in _parameters
                    setattr(self.module, name_w, w.data.clone())              # add original back as _buffer to make distributed happy even if not really a buffer... switch buffer sharing off in DDP
            #assert 0

        elif isinstance(self.module, nn.Embedding):
            for name_w in self.weights:
                w = getattr(self.module, name_w)
                assert isinstance(w, nn.Parameter), "weight name %s should be a Parameter() in module" % (name_w)
                delattr(self.module, name_w)                              # del from _parameters
                setattr(self.module, name_w + '_raw', w)                  # re-register as _raw in _parameters
                setattr(self.module, name_w, w.data.clone())              # add original back as _buffer to make distributed happy even if not really a buffer... switch buffer sharing off in DDP
        elif isinstance(self.module, gLSTM_v1_0_1) or isinstance(self.module, gLSTM_v1_0_2) or isinstance(self.module, gLSTM_v1_0_3) or isinstance(self.module, gLSTM_v1_0_4) or isinstance(self.module, gLSTM_v1_0_5) or isinstance(self.module, gLSTM_v1_0_6):
            for name_w in self.weights:
                w = getattr(self.module, name_w)
                assert isinstance(w, nn.Parameter), "weight name %s should be a Parameter() in module" % (name_w)
                delattr(self.module, name_w)                              # del from _parameters
                setattr(self.module, name_w + '_raw', w)                  # re-register as _raw in _parameters
                setattr(self.module, name_w, w.data.clone())              # add original back as _buffer to make distributed happy even if not really a buffer... switch buffer sharing off in DDP
                #print(type(w.clone()))
                #assert 0
        #elif isinstance(self.module, gLSTM):
            #pass
        else:
            raise NotImplementedError("Not tested, check...")


    # to invalidate mask if switching from eval to train or vica versa
    def train(self, mode=True):
        if self.training != mode:
            self.initialized = False
        ret = super(WeightDrop, self).train(mode)
        return ret


    def forward(self, *args, **kwargs):
        #print(self.freeze)
        if not self.initialized or self.training and self.draw_mask_prob > np.random.uniform(0, 1) and not self.freeze:
            for name_w in self.weights:
                #print('-', name_w, self.draw_mask_prob, self.dropout, self.initialized, self.training)
                raw_w = getattr(self.module, name_w + '_raw')
                if self.dropout != 0.0:
                    w = nn.functional.dropout(raw_w, p=self.dropout, training=self.training)       # derive a Tensor from Parameter, returns tensor from param only if training and dropout > 0
                    if not self.training:
                        w = w.data
                else:
                    #w = raw_w.data.clone()          # *1.0 to force to create a new tensor... for DDP  # if dropout is 0 and requires_grad=False, returns Parameters not Tensor, and then it get registered...
                    w = raw_w.data                       # *1.0 to force to create a new tensor... for DDP  # if dropout is 0 and requires_grad=False, returns Parameters not Tensor, and then it get registered...
                    #print(type(w))
                    #w = raw_w.data.clone()                       # *1.0 to force to create a new tensor... for DDP  # if dropout is 0 and requires_grad=False, returns Parameters not Tensor, and then it get registered...
                    #print(type(w))
                    #w = raw_w.clone()                       # *1.0 to force to create a new tensor... for DDP  # if dropout is 0 and requires_grad=False, returns Parameters not Tensor, and then it get registered...
                    #print(type(w))
                    #w = raw_w * 1.0                       # *1.0 to force to create a new tensor... for DDP  # if dropout is 0 and requires_grad=False, returns Parameters not Tensor, and then it get registered...
                    #print(type(w))
                    #w = nn.functional.dropout(raw_w, p=self.dropout, training=self.training)       # derive a Tensor from Parameter, returns tensor from param only if training and dropout > 0
                    #print(type(w))
                #print(type(w))
                setattr(self.module, name_w, w)                                                    # must not be register in _parameters! will not be re-registered as buffer see module.py
                                                                                                   # Something is still wrong, dropout == 0.0 dies with DDP... TODO
                # instead of re-registering overwrite elements,
                #print(type(w))
                #print(type(raw_w))
                #print(w.type())
                #print(raw_w.type())
                #getattr(self.module, name_w)[:] = w[:]                                              # buffer is not moved to gpu? this is not working...
            self.initialized = True
        return self.module.forward(*args, **kwargs)
