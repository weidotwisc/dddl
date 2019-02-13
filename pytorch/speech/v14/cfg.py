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

trainData = 'data/trn.hdf5'
heldData  = 'data/hld.hdf5'
indexFile = 'param/trn.idx'
