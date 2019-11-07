from torchvision.models import resnet50, resnet152
from scripts.thop.profile import profile
import torch
from scripts.thop.utils import clever_format
import torch.nn as nn


import search.fbnet_building_blocks.fbnet_builder as fbnet_builder

IMAGENET_CLASSES = 21841

model = resnet152()
model.fc = nn.Linear(2048, IMAGENET_CLASSES)
input = torch.randn(1, 3, 224, 224)

flops, params = profile(model, inputs=(input, ), verbose= False)
flops, params = clever_format([flops, params], "%.3f")
print(flops, params)

for net_type in ['fbnet_c', 'fbnet_c2_double', 'fbnet_c_doublehalf', 'fbnet_c_simple']:
    fbnet = fbnet_builder.get_model(arch= net_type, cnt_classes=IMAGENET_CLASSES)

    flops, params = profile(fbnet, inputs=(input, ), verbose= True)
    flops, params = clever_format([flops, params], "%.3f")
    print(net_type, flops, params)


