"""Generate a pickled index for the training data to save time."""

import argparse
import cfg
import h5py
import logging
import os
import sys
import tmpcache

from speechdata import SpeechHDF5Dataset

parser = argparse.ArgumentParser(__doc__)
parser.add_argument('-p','--jid',default=0,type=int,help='job index')
args = parser.parse_args()

HDF5Data = cfg.HDF5Dir + '/trn.hdf5.' + str(args.jid)
indexFile = cfg.HDF5Dir + '/trn.hdf5.' + str(args.jid) + '.idx'

# configure event logging
fmt = '%(asctime)s - %(levelname)-8s - %(name)-8s - %(message)s'
numeric_level = getattr(logging, 'DEBUG', None)
if not isinstance(numeric_level, int):
    raise ValueError('Invalid log level: DEBUG')
logging.basicConfig(format=fmt,level=numeric_level,stream=sys.stdout)
logger = logging.getLogger('genIndex.py')


# training data index generation
logger.debug('Setting up training data access')
trnD = SpeechHDF5Dataset(HDF5Data)
trnD.saveIndex(indexFile)

