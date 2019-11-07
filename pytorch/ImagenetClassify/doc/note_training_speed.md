# Initial observations

-- 1 epoch vs 0th epoch time
-- data loading time analyze 
-- random / sequential loading 

The parallelism had some issues. Here are some speed testing results using *resnext101_32x8d*. 
1. On WSC 
* 1 gpu, 1 epoch, 30 hours
* 6 gpu (wsc), 1 epoch, 15(16) hours # oddly, the distributed setting is actually slightly slower than the dataParallel setting. Could it be because of the GPU communication is slow within one node? 
* 6 * 2 nodes (wsc), 1 epoch, 8 hours # significantly faster 
* 6 * 4 nodes (wsc), 1 epoch, 17 hours (workers/gpu=50 made it even slower)
* 6 * 6 nodes (wsc), 1 epoch, 16 hours
2. On f48 (scales well on Resnext101)
* 8 gpu (dk), 1 epoch, 9 hours 
* 8 * 2 nodes (dk), 1 epoch,  4 hours  
* 8 * 4 nodes (dk), 1 epoch,  2.5 hours 

# Deeper analysis 
1. When the GPU are waiting for communication, the utlity shows 100% usage. 
2. Much more variance is observed from running ImageNet22k or ImageNet1k (but with added classes). Same observation

## WSS speed testing results 
**ImageNet 22k classes, Batch size 32x#gpu, Resnext101, workers/gpu=16**



num gpu  | avg/max data load time | batch total time | pre-load time
------------ | ------------- | ------------- | ------------- 
1 GPU | 0.00262 | -- | 131
6 GPU x 1 nodes | 0.00217 | 0.466 | 131
6 GPU x 2 nodes | 0.00211 | 0.488 | 131 (It seems to have worked)
6 GPU x 6 nodes | 0.00236 | 0.528 | 127


1 gpu
Data MAX 0.00304 (0.00262)	Data MEAN 0.00304 (0.00262)	Forward MAX 0.12750 (0.12749)	Forward MEAN 0.12750 (0.12749)	
Backward MAX 0.10378 (0.10202)	Backward MEAN 0.10378 (0.10202)	Ave Grad MAX 0.01826 (0.01585)	Ave Grad MEAN 0.01826 (0.01585)	
Step MAX 0.15782 (0.16358)	Step MEAN 0.15782 (0.16358)	

1 node, 6 gpu
Data MAX 0.00198 (0.00218)	Data MEAN 0.00170 (0.00165)	Forward MAX 0.13208 (0.13210)	Forward MEAN 0.13185 (0.13184)	
Backward MAX 0.08902 (0.08690)	Backward MEAN 0.07893 (0.07948)	Ave Grad MAX 0.01826 (0.01718)	Ave Grad MEAN 0.01588 (0.01580)	
Step MAX 0.24388 (0.24163)	Step MEAN 0.23778 (0.23662)	

2 nodes, 12 gpu
Data MAX 0.00209 (0.00211)	Data MEAN 0.00148 (0.00155)	Forward MAX 0.13040 (0.13107)	Forward MEAN 0.13024 (0.13084)	
Backward MAX 0.10058 (0.09003)	Backward MEAN 0.08128 (0.07874)	Ave Grad MAX 0.01807 (0.01852)	Ave Grad MEAN 0.01569 (0.01593)	
Step MAX 0.26298 (0.26673)	Step MEAN 0.25697 (0.26104)	

6 nodes, 36 gpu
Data MAX 0.00202 (0.00236)	Data MEAN 0.00164 (0.00161)	Forward MAX 0.13426 (0.13669)	Forward MEAN 0.13399 (0.13620)	
Backward MAX 0.08779 (0.09654)	Backward MEAN 0.07802 (0.07831)	Ave Grad MAX 0.02113 (0.02159)	Ave Grad MEAN 0.01598 (0.01603)	
Step MAX 0.30015 (0.30250)	Step MEAN 0.29454 (0.29613)	


## David's server speed testing results 

**ImageNet 22k classes, Batch size 32x#gpu, Resnext101, workers/gpu=16**

num gpu  | avg/max data load time | batch total time | pre-load time
------------ | ------------- | ------------- | ------------- 
1 GPU | 0.007 | 0.593 - 0.593| 269
2 GPU | 0.006 | 0.803 - 0.774 | 269
4 GPU | 0.008  | 0.799 - 0.742 | 285
8 GPU | 0.009 | 0.669 - 0.666 | 313
8 GPU x 4 nodes | 0.00820 - 0.01393 | 1.031 -- 1.027 | 236

-- imagenet22k
Epoch: [2][3062/6917]	Time 0.985 (1.031)	Data 0.000 (0.000)	Loss 4.6743 (4.7116)	Prec@1 19.336 (18.053)	Prec@5 38.867 (38.108)
Data MAX 0.01209 (0.01391)	Data MEAN 0.00726 (0.00820)	Forward MAX 0.17290 (0.18713)	Forward MEAN 0.16944 (0.18298)	
Backward MAX 0.09129 (0.10626)	Backward MEAN 0.08010 (0.08189)	Ave Grad MAX 0.02574 (0.02695)	Ave Grad MEAN 0.01559 (0.01606)	
Step MAX 0.72201 (0.75368)	Step MEAN 0.71293 (0.74161)	

-- imagenet1k x 21841 classes 
Epoch: [3][967/1252]	Time 0.998 (1.027)	Data 0.000 (0.000)	Loss 2.7502 (2.8524)	Prec@1 44.434 (39.746)	Prec@5 64.648 (63.836)
Data MAX 0.01393 (0.01267)	Data MEAN 0.00829 (0.00814)	Forward MAX 0.17399 (0.18412)	Forward MEAN 0.17096 (0.18095)	
Backward MAX 0.10765 (0.10814)	Backward MEAN 0.08143 (0.08268)	Ave Grad MAX 0.02733 (0.02684)	Ave Grad MEAN 0.01593 (0.01648)	
Step MAX 0.73252 (0.75175)	Step MEAN 0.72168 (0.73921)	

**ImageNet 1k, Batch size 32x#gpu, Resnext101, workers/gpu=16**

num gpu  | Data loading time | batch total time | pre-load time
------------ | ------------- | ------------- | ------------- 
1 GPU | 0.007 | 0.486 | 263s
2 GPU | 0.007 | 0.567 | 279s
4 GPU | 0.007  | 0.642  | 308
8 GPU | 0.012  | 0.623  | 288
8 GPU x 2 nodes | 0.009 | 0.798 | 322
8 GPU x 4 nodes | 0.008 | 0.871 | 342

**ImageNet 22k, Batch size 32 x#gpu, RandWire, workers/gpu=16**

num gpu  | Data loading time | batch total time | pre-load time
------------ | ------------- | ------------- | ------------- 
1 GPU | 0.x | 0.x | x
2 GPU | 0.x | 0.x | x
4 GPU | 0.x  | 0.x | x
8 GPU | 0.x  | 0.x | x
8 GPU x 4 nodes | 0.01249 | 4.411 !!! | 244
8 GPU x 4 nodes (1k) | 0.01249 | 6.558 !!! | 244

Epoch: [0][2008/6917]	Time 4.898 (4.423)	Data 0.000 (0.000)	Loss 7.9372 (8.7925)	Prec@1 0.781 (0.327)	Prec@5 4.199 (1.265)
Data MAX 0.01249 (0.01309)	Data MEAN 0.00848 (0.00820)	Forward MAX 0.10783 (0.11874)	Forward MEAN 0.10255 (0.11432)	
Backward MAX 0.11206 (0.11691)	Backward MEAN 0.08951 (0.08581)	Ave Grad MAX 0.05651 (0.05311)	Ave Grad MEAN 0.03482 (0.03388)	
Step MAX 4.69561 (4.21089)	Step MEAN 4.66214 (4.18075)	

**ImageNet 1k, Batch size 32 x#gpu, RandWire, workers/gpu=16**

num gpu  | Data loading time | batch total time | pre-load time
------------ | ------------- | ------------- | ------------- 
1 GPU | 0.005 | 0.211 | 265
2 GPU | 0.005 | 0.224 | 281
4 GPU | 0.006  | 0.260 | 286
8 GPU | 0.006  | 0.251 | 286
8 GPU x 2 nodes | 0.007 | 0.330 | 320
8 GPU x 2 nodes | 0.036 | 0.533 | 325 (batch size = 128)
8 GPU x 2 nodes | 0.028 | 0.504 | 790 (workers=96/gpu, batch size = 128)
8 GPU x 4 nodes | ??? | ??? | 244

# Other minor tasks 
1. Log file is not saved correctly with multi-node training 
2. Check the consistency of multi-node training training/validation accuracy with single-node training 
3. Change missing_file.txt directory 



