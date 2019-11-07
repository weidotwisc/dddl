from __future__ import division
import argparse
import os
import yaml
import sys
import torch
from graph_tool.all import *

from ensrand.utils import Node, get_graph_info, build_graph, save_graph, load_graph
import networkx as nx
import collections

# sys.path.insert(0, r'./')

from ensrand.model import CNN

Node = collections.namedtuple('Node', ['id', 'inputs', 'type'])


cwd = os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
print(os.getcwd())

parser = argparse.ArgumentParser(
    description='Pytorch Imagenet Training')
parser.add_argument('--config', default='rwnn/configs/config_regular_c109_n32_DK.yaml')
parser.add_argument('--model_dir', type=str)
parser.add_argument('--resume', default=False, help='resume')

args = parser.parse_args()

def merge_graph(g1, g2):
    g = g1





def main():
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    for key in config:
        for k, v in config[key].items():
            setattr(args, k, v)

    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir)


    graph1 = nx.random_graphs.connected_watts_strogatz_graph(args.nodes // 2, args.K, args.P, tries=200, seed=args.seed)
    graph2 = nx.random_graphs.connected_watts_strogatz_graph(args.nodes, args.K, args.P, tries=200, seed=args.seed)
    graph3 = nx.random_graphs.connected_watts_strogatz_graph(args.nodes, args.K, args.P, tries=200, seed=args.seed)
    graph4 = nx.random_graphs.connected_watts_strogatz_graph(args.nodes, args.K, args.P, tries=200, seed=args.seed)

    graph = [graph1, graph2, graph3, graph4]
    graph_ns = [0, args.nodes//2, args.nodes//2+args.nodes, args.nodes//2+args.nodes*2]

    g = Graph()

    all_nodes = []
    for v in range(args.nodes*3+args.nodes//2):
        all_nodes.append(g.add_vertex())

    for i in range(4):
        current_g = graph[i]
        for e_iter in current_g.edges:
            s = e_iter[0] + graph_ns[i]
            d = e_iter[1] + graph_ns[i]
            print(e_iter)

            g.add_edge(all_nodes[s], all_nodes[d])

    g.add_edge(all_nodes[graph_ns[1]-1], all_nodes[graph_ns[1]+1])
    g.add_edge(all_nodes[graph_ns[2]-1], all_nodes[graph_ns[2]+ 1])
    g.add_edge(all_nodes[graph_ns[3]-1], all_nodes[graph_ns[3]+1])

    # g.add_edge(all_nodes[1], all_nodes[100])


    graph_draw(g, vertex_text=g.vertex_index, vertex_font_size=18, output_size=(200, 200),
               output="output/graph.png")


if __name__ == '__main__':
    main()
