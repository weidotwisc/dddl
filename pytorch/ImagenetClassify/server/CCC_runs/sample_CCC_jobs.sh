#!/usr/bin/env bash

jbsub -out log/logs/alexnet.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a alexnet --exp-name alexnet
jbsub -out log/logs/densenet121.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a densenet121 --exp-name densenet121
jbsub -out log/logs/resnet101.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a resnet101 --exp-name resnet101
jbsub -out log/logs/resnet50.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a resnet50 --exp-name resnet50
jbsub -out log/logs/resnet34.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a resnet34 --exp-name resnet34
jbsub -out log/logs/resnet18.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a resnet18 --exp-name resnet18
jbsub -out log/logs/vgg16.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a vgg16 --exp-name vgg16


jbsub -out log/logs/alexnet_pretrained.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a alexnet --exp-name alexnet_pretrained --pretrained
jbsub -out log/logs/densenet121_pretrained.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a densenet121 --exp-name densenet121_pretrained --pretrained
jbsub -out log/logs/resnet101_pretrained.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a resnet101 --exp-name resnet101_pretrained --pretrained
jbsub -out log/logs/resnet50_pretrained.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a resnet50 --exp-name resnet50_pretrained --pretrained
jbsub -out log/logs/resnet34_pretrained.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a resnet34 --exp-name resnet34_pretrained --pretrained
jbsub -out log/logs/resnet18_pretrained.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a resnet18 --exp-name resnet18_pretrained --pretrained
jbsub -out log/logs/vgg16_pretrained.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a vgg16 --exp-name vgg16_pretrained --pretrained


jbsub -out log/logs/resnet50_worker1.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a resnet50 --exp-name resnet50_worker1 --workers 1
jbsub -out log/logs/resnet34_worker1.txt -queue x86_6h -cores 1+1 -mem 50g python classify/main_cifar.py -a resnet34 --exp-name resnet34_worker1 --workers 1


