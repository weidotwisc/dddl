#!/usr/bin/bash
f1=/mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.idx
f2=/mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld.hdf5
f3=/mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.hdf5
f1=/mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.idx
f2=/mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld_300hr.hdf5
f3=/mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.hdf5

# ssh d5 "cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.idx /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld_300hr.hdf5 /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.hdf5 /tmp" &
# ssh d6 "cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.idx /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld_300hr.hdf5 /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.hdf5 /tmp" &
# ssh d7 "cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.idx /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld_300hr.hdf5 /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.hdf5 /tmp" &
# ssh d8 "cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.idx /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld_300hr.hdf5 /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.hdf5 /tmp" &
# ssh d9 "cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.idx /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld_300hr.hdf5 /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn_300hr.hdf5 /tmp" &

ssh d5 "cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.idx /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld.hdf5 /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.hdf5 /tmp" &
ssh d6 "cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.idx /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld.hdf5 /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.hdf5 /tmp" &
ssh d7 "cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.idx /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld.hdf5 /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.hdf5 /tmp" &
ssh d8 "cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.idx /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld.hdf5 /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.hdf5 /tmp" &
ssh d9 "cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.idx /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/hld.hdf5 /tmp; cp -rf /mnt/nfs/nfsshare/user_homes/weiz/data/speech/trn.hdf5 /tmp" &


wait
