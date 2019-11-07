from __future__ import division
import argparse
import os
import yaml
import sys
import torch


# sys.path.insert(0, r'./')

from ensrand.model import CNN

cwd = os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
print(os.getcwd())

parser = argparse.ArgumentParser(
    description='Pytorch Imagenet Training')
parser.add_argument('--config', default='ensrand/configs/config_regular_c109_n32.yaml')
parser.add_argument('--model_dir', type=str)
parser.add_argument('--resume', default=False, help='resume')

args = parser.parse_args()

def main():
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    for key in config:
        for k, v in config[key].items():
            setattr(args, k, v)

    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir)

    model = CNN(args)


    print(args)

    x = torch.randn(1, 3, 224, 224).requires_grad_(False)

    from torchviz import make_dot
    g = make_dot(model(x), params=dict(model.named_parameters()))
    g.render(view=True, filename= "output/graphviz")

    import hiddenlayer as hl
    k = hl.build_graph(model, x)
    k.save('output/graph_hiddenlayer')



if __name__ == '__main__':
    main()
