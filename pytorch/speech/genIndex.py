"""Generate a pickled index for the training data to save time."""

import cfg
import h5py
import logging
import os
import sys
import tmpcache

from speechdata import SpeechHDF5Dataset

# output directory
try:
    os.makedirs(os.path.dirname(cfg.indexFile))
except:
    if not os.path.isdir(os.path.dirname(cfg.indexFile)):
        raise

# configure event logging
fmt = '%(asctime)s - %(levelname)-8s - %(name)-8s - %(message)s'
numeric_level = getattr(logging, 'DEBUG', None)
if not isinstance(numeric_level, int):
    raise ValueError('Invalid log level: DEBUG')
logging.basicConfig(format=fmt,level=numeric_level,stream=sys.stdout)
logger = logging.getLogger('genIndex.py')

# cache data in /tmp for speed -- class cleans up on exit
cache = tmpcache.TmpCache()
trainData = cache.cache(cfg.trainData)

# training data index generation
logger.debug('Setting up training data access')
trnF = h5py.File(trainData,'r')
trnD = SpeechHDF5Dataset(trnF,cfg.seqN)
trnD.saveIndex(cfg.indexFile)

trnF.close()
