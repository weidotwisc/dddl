# Summit server setup 

```
source ~/PowerAI.sh 
```

Kill jobs: 



# WSC server setup
```
source ~/PowerAI_setup.sh 
```

LSF commonly used commands: https://github.ibm.com/DCS-research/WSC-coral/wiki/LSF-Documentation

LSF is entirely command line driven, with no supplied GUI. LSF Platform HPC normally supplies a GUI for LSF, but Platform HPC is not deployed in WSC.

lsid : displays the current LSF version number, the cluster name, and the master host name
lshosts : displays hosts and their static resource information
bhosts : displays hosts and their static and dynamic resources
lsload : displays load information for hosts
bjobs : displays and filters information about LSF jobs. Specify one or more job IDs (and, optionally, an array index list) to display information about specific jobs (and job arrays)
bqueues : displays information about queues
bsub : submits a job to LSF by running the specified command and its arguments
brsvs : displays advance reservations (see lsf admin page for info on creating reservations)
bmgroup : displays information about host groups and compute units
bkill: sends signals to kill, suspend, or resume unfinished jobs

Kill jobs
```
bjobs
386	 bkill --all
387	 bkill -a
```

check jobs
```
 bjobs -u all

```

# DK server setup

`

1. set up python path and environment

```
conda deactivate && conda activate imagenet && cd ~/workspace/ImagenetClassify
export NCCL_SOCKET_IFNAME=enp11s0f1
export NCCL_IB_DISABLE=1


Node d3, enp11s0f1, 192.168.143.77

```

1.5. (optional) distributed training setup

```
export WORLD_SIZE=2
export RANK=1

export WORLD_SIZE=2
export RANK=0

```
2. set up input and output folders

```
# first, mark dataset folder as "excluded" in pycharm, so it does not slow down the IDE
ln -sf ~/dataset/imagenet dataset/data
ln -sf ~/output/imagenet output

``

Kill jobs: 
```
#!/bin/bash

# kill all running gpu jobs

```
kill $(nvidia-smi | sed -n 's/|\s*[0-9]*\s*\([0-9]*\)\s*.*/\1/p' | sort | uniq | sed '/^$/d')

```



ssh d4 "kill $(nvidia-smi | sed -n 's/|\s*[0-9]*\s*\([0-9]*\)\s*.*/\1/p' | sort | uniq | sed '/^$/d')"; 

ssh d5 "kill $(nvidia-smi | sed -n 's/|\s*[0-9]*\s*\([0-9]*\)\s*.*/\1/p' | sort | uniq | sed '/^$/d')"; 

ssh d7 "kill $(nvidia-smi | sed -n 's/|\s*[0-9]*\s*\([0-9]*\)\s*.*/\1/p' | sort | uniq | sed '/^$/d')"; 

ssh d8 "kill $(nvidia-smi | sed -n 's/|\s*[0-9]*\s*\([0-9]*\)\s*.*/\1/p' | sort | uniq | sed '/^$/d')"; 
```

```


# watch -n0.01 nvidia-smi

```



# CCC setup


1. set up input and output folders

```
# first, mark dataset folder as "excluded" in pycharm, so it does not slow down the IDE
ln -sf /dccstor/foodvr1/dataset dataset/data
ln -sf /dccstor/foodvr1/output/imagenet output


```


export NCCL_SOCKET_IFNAME=enP5p1s0f0  
export NCCL_IB_DISABLE=1


# ip address: 10.3.2.8 

pyblc <- maybe working? ->
