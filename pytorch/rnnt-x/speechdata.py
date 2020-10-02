import bisect
import h5py
import logging
import numpy as np
import torch.utils.data as data
import random, os, math
import cfg
import pickle

class SubsetSequentialSampler(data.sampler.Sampler):
    """
    Samples elements sequentially from a given list of indices.

    Arguments:
        indices (list): a list of indices
    """

    def __init__(self, indices):
        self.indices = indices
        
    def __iter__(self):
        return (self.indices[i] for i in range(len(self.indices)))

    def __len__(self):
        return len(self.indices)

class SpeechHDF5Dataset(data.Dataset):
    def __init__(self,h5file,indexFile=None):
        self.h5file = h5file
        self.ctxN =2
        self.logger = logging.getLogger(__name__)

        if indexFile is not None:
            with open(indexFile,'rb') as idxF:
                self.uttL = pickle.load(idxF)
            idxF.close()
            with h5py.File(self.h5file, 'r') as db:
                for uttG in db.values():
                    utt = uttG.name
                    frameN = uttG.attrs['frameN']
                    lab = db[utt+'/lab']
                    labN = lab.shape[0]
            self.len_ = len(self.uttL)
            rest = self.len_ % cfg.batchN
            self.len_ -= rest # ensures multiple of batchN
            self.lambda_bound = 0.4
            self.db = None
        else:
            self.uttL = list()
            with h5py.File(self.h5file, 'r') as db:
                for uttG in db.values():
                    utt = uttG.name
                    frameN = uttG.attrs['frameN']
                    lab = db[utt+'/lab']
                    labN = lab.shape[0]
                    if frameN <= cfg.max_len and labN <= frameN*cfg.max_ratio:
                        self.uttL.append((utt,frameN))
            self.len_ = len(self.uttL)
            rest = self.len_ % cfg.batchN
            self.len_ -= rest # ensures multiple of batchN
            self.lambda_bound = 0.4
            self.db = None
        return

    def __len__(self):
        return self.len_

    def __getitem__(self, idx):
        if idx >= self.len_:
            raise IndexError
        if idx < 0:#cfg.batchN: 
            utt = self.uttL[self.len_-idx-1][0]
        else:
            utt = self.uttL[idx][0]
        if self.db is None:
            self.db = h5py.File(self.h5file, 'r') 
        lab = self.db[utt+'/lab']
        buf = self.db[utt+'/logmel']
        frameN = buf.shape[0]
        logmel = np.pad(buf,((self.ctxN,self.ctxN),(0,0)),'edge')

        if random.randint(0,9) <= 7: # add noise for 80% of utts in spectral domain
            idx2 = min(max(0, idx + random.randint(-1000, 1000)), self.len_-1)        
            utt2 = '%010d'%idx2
            if utt2+'/logmel' in self.db:
                buf2 = self.db[utt2+'/logmel']
                logmel2 = np.pad(buf2,((self.ctxN,self.ctxN),(0,0)),'edge')
                logmel2.resize(logmel.shape)
                logmel2 += math.log(self.lambda_bound)
                logmel = np.logaddexp(logmel, logmel2)

        input = logmel
        resetVal = input.mean()
        t_size, f_size = input.shape
        # mask freq
        if np.random.uniform() < cfg.fmask_prob:
            num = random.randint(1, cfg.fmask_m)
            
            for c in range(num):
                f = random.randint(1, cfg.fmask_F)
                f0 = random.randint(0, f_size - f)
                input[:, f0:f0+f] = resetVal
        # mask time
        if np.random.uniform() < cfg.tmask_prob:
            num = random.randint(1, max(1, min(cfg.tmask_m, int(float(t_size)*cfg.tmask_m_relative_max))))
            
            for c in range(num):
                #t = random.randint(1, max(1, min(cfg.tmask_T, int(float(t_size)*cfg.tmask_relative_max))))
                t = random.randint(1, min(cfg.tmask_T, t_size))
                t0 = random.randint(0, t_size - t)
                input[t0:t0+t, :] = resetVal

        # this is special-purpose (bad) but fast (good)
        delta = logmel[2:,:] - logmel[:-2,:]
        ddelta = delta[2:,:] - delta[:-2,:]
            
        # implement decimation here
        ldd  = np.concatenate((logmel[2:-2,:],delta[1:-1,:],ddelta),axis=1)
        ldd_shift = np.roll(ldd, -1, axis=0)
        out = np.concatenate((ldd,ldd_shift),axis=1)
        even = range(random.randint(0,1), frameN, 2)
        fea = out[even]
        return fea, np.copy(lab) # needs a copy bc lab doesn't exist once hdf5 file is closed


    def saveIndex(self,indexFile):
        with open(indexFile,'wb') as idxF:
            pickle.dump(self.uttL,idxF,pickle.HIGHEST_PROTOCOL)
        return

