seed      = 10598

# Network topology and config
type_           = 'LSTM'
inDim           = 240
rnnDepth_tr     = 6
rnnHid_tr       = 640
bidir_tr        = True
projDim_in_pr   = 10
rnnDepth_pr     = 1
rnnHid_pr       = 1024
bidir_pr        = False
projDim_joint   = 256
outDim          = 42 
initscale       = 1

batchN          = 15 
max_len         = 2000
max_prod        = 100000
max_ratio       = 0.333  # ratio of lab_len / seq_len

clip            = 10.0
dropout         = 0.25
wdropout        = 0.25
emb_dropout     = 0.05

lr              = 0.1
momentum        = 0.9
dampening       = 0
weight_decay    = 0
nesterov        = True

paramDir        = 'param'

trainData       = 'trn.hdf5'
heldData        = 'hld.hdf5'
