import os
import sys
import torch, torchvision
from models import  *
import ckpt

def get_a_model(model_name):
    net=None
    print('==> Building model..')
    if(model_name =='vgg'):
        net = VGG('VGG19')
    elif(model_name=='resnet'):
        net = ResNet18()
    elif(model_name=='preactresnet'):
        net = PreActResNet18()
    elif(model_name=='googlenet'):
        net = GoogLeNet()
    elif(model_name=='densenet'):
        net = DenseNet121()
    elif(model_name=='resnext'):
        net = ResNeXt29_2x64d()
    elif(model_name=='mobilenet'):
        net = MobileNet()
    elif(model_name=='mobilenetv2'):
        net = MobileNetV2()
    elif(model_name=='dpn92'):
        net = DPN92()
    elif(model_name=='shufflenetg2'):
        net = ShuffleNetG2()
    elif(model_name=='senet18'):
        net = SENet18()
    elif(model_name=='shufflenet'):
        net = ShuffleNetV2(1)
    elif(model_name=='efficientnetb0'):
        net = EfficientNetB0()
    else:
        print('unknown net', model_name)
        sys.exit(-1)
    return net

def load(model_name, ckpt_file_path):
    net = get_a_model(model_name)
    ckpt.load_a_model(net,ckpt_file_path)
    return net
    
    