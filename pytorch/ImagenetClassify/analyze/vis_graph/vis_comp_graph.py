import torch

from torchvision.models import resnext50_32x4d

import os
import sys

cwd = os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
print(os.getcwd())
# sys.path.insert(0, r'./')

# visualize the shape of the network

model = resnext50_32x4d()
x = torch.randn(1, 3, 227, 227).requires_grad_(False)
y = model(x)

from torchviz import make_dot, make_dot_from_trace
g = make_dot(model(x), params=dict(model.named_parameters()))
g.render(view=True, filename= "output/graphviz")

import hiddenlayer as hl
k = hl.build_graph(model, x)
k.save('output/graph_hiddenlayer')

# print out flops and network size