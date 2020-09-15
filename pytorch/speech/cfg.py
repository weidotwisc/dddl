seed      = 10598

type_     = 'LSTM'
inN       = 260
hidN      = 512
layerN    = 6
projN     = 256
outN      = 32000

seqN      = 21
batchN    = 256
clip      = 10.0
dropout   = 0.25

lr           = 1.0
momentum     = 0.9
dampening    = 0
weight_decay = 0
nesterov     = True

paramDir  = 'param'
rank=0 #added by weiz 2020-02-07
#trainData = 'data/trn.hdf5'
#trainData = 'data/hld.hdf5' ## Wei hack
#heldData  = 'data/hld.hdf5'
#indexFile = 'param/trn.idx'

# trainData = '/mnt/ramdisk/trn.hdf5'
# heldData  = '/mnt/ramdisk/hld.hdf5'
# indexFile = '/mnt/ramdisk/trn.idx'

# trainData = '/nvme0/SPEECH/trn.hdf5'
# heldData  = '/nvme0/SPEECH/hld.hdf5'
# indexFile = '/nvme0/SPEECH/trn.idx'

trainData = '/nvme0/SPEECH/trn_300hr.hdf5'
heldData  = '/nvme0/SPEECH/hld_300hr.hdf5'
indexFile = '/nvme0/SPEECH/trn_300hr.idx'

trainData = '/mnt/nfs/d3nvme0/userhomes/weiz/old_homedir/data/SPEECH/trn_300hr.hdf5'
heldData  = '/mnt/nfs/d3nvme0/userhomes/weiz/old_homedir/data/SPEECH/hld_300hr.hdf5'
indexFile = '/mnt/nfs/d3nvme0/userhomes/weiz/old_homedir/data/SPEECH/trn_300hr.idx'
