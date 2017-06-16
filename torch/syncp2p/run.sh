rm -fr ./log.stdout
rm -fr ./log.stderr
(mpirun -np 4 th train.lua --max_epoch 10 --model vgg_bn_drop -s logs/vgg -batchSize 128 --epoch_step 25 --type cuda --np 4 > log.stderr) &> log.stderr
