# reference https://github.com/torch/nn/blob/master/Module.lua
# from lenet import LeNet
# weiz@us.ibm.com
import torch

# net = LeNet()
# net.zero_grad()

def get_parameters(network):
    """
    caveats:
    1. can only be called after first loss.backward (so that grad variables are created)
    2. the tensors are all zero (so if you want to initialization plz reinitialize)
    """
    total_size = 0
    tensor_type = None
    for parameter in network.parameters():
        #print("weiz tensor type: ", type(parameter.data))
        if tensor_type == None:
            tensor_type = type(parameter.data)
        total_size += parameter.nelement()
    tensor_type ='torch.cuda.FloatTensor'    # Wei hard coded on 2018-04-04, don't know why it suddenly stopped working, as the type(parameter.data) returns <class 'torch.autograd.variable.Variable'> now
    print("total size: ", total_size)
    print("tensor type: ", tensor_type)
    
    tensor = torch.Tensor(total_size).type(tensor_type)
    storage = tensor.storage()
    grad_tensor = torch.Tensor(total_size).type(tensor_type)
    grad_storage = grad_tensor.storage()

    print("create new continuous storage")
    current_offset = 0
    for parameter in network.parameters():
        backup = parameter.data.clone()
        parameter.data.set_(storage, current_offset, parameter.data.size())
        parameter.data.copy_(backup)
        parameter.grad.data.set_(grad_storage, current_offset, parameter.data.size())
        current_offset += parameter.data.nelement()
        print("parameter storage offset: ", parameter.data.storage_offset())
    
    print("The C pointer: ", storage.data_ptr())
    print("The C pointer for grad: ", grad_storage.data_ptr())
    print("Is contiguous memory? ", tensor.is_contiguous())
    print("Is grad contiguous memory? ", grad_tensor.is_contiguous())

    return tensor, grad_tensor

# get_parameters(net)
