import os
import torch
import torchvision
import torchvision.transforms as transforms
import dddl
import dddl_sampler.DddlSampler as DddlSampler

# return train loader, trainsampler and testloader.
# trainsampler is used by dddl sampler to set epoch and reshuffle each time
def get_data_loaders(train_bs):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
    
    

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    if(dddl.sync_mode > 0):
        train_sampler = DddlSampler(trainset)
    else:
        train_sampler = None
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=train_bs, shuffle=(train_sampler is None), num_workers=2, pin_memory=True, sampler= train_sampler)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=2)
    
    return trainloader, train_sampler, testloader