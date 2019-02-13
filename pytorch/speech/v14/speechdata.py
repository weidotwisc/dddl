import bisect
import h5py
import logging
import numpy as np
import cPickle as pickle
import torch.utils.data as data

def scramble(n):
    """Scramble a range(0,n) so successive elements are far apart."""
    retL = [0]
    taken = set([0])
    inc = n
    while len(taken) < n:
        inc = (inc + 1) // 2
        m = len(retL)
        for i in range(m):
            c = retL[i] + inc
            if c >= n:
                c -= n
            if c not in taken:
                retL.append(c)
                taken.add(c)
    return retL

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
    def __init__(self,h5file,seqN,indexFile=None):
        self.h5file = h5file
        self.seqN = seqN
        self.ctxN = 2
        self.logger = logging.getLogger(__name__)
        if indexFile is not None:
            with open(indexFile,'rb') as idxF:
                self.len_ = pickle.load(idxF)
                self.keyL = pickle.load(idxF)
                self.segL = pickle.load(idxF)
        else:
            self.len_ = 0
            self.keyL = list()
            self.segL = list()
            for spkG in self.h5file.itervalues():
                spk = spkG.name
                for name, elt in spkG.iteritems():
                    if name == 'ivec':
                        continue
                    uid = name
                    frameN = elt.attrs['frameN']
                    if frameN < self.seqN:
                        self.logger.warn('Skipping %s#%s -- too short'%(spk,uid))
                        continue
                    self.keyL.append(self.len_)
                    self.segL.append((spk,uid))
                    self.len_ += frameN - self.seqN + 1
        return

    def __len__(self):
        return self.len_

    def __getitem__(self, idx):
        if idx >= self.len_:
            raise IndexError
        key = bisect.bisect(self.keyL, idx) - 1
        spk, uid = self.segL[key]
        fr = idx - self.keyL[key]
        ivec  = self.h5file[spk+'/ivec']
        fmllr = self.h5file[spk+'/'+uid+'/fmllr'][fr:fr+self.seqN,:]
        lab   = self.h5file[spk+'/'+uid+'/lab'][0,fr:fr+self.seqN]
        frameN = self.h5file[spk+'/'+uid].attrs['frameN']
        beg = fr - self.ctxN
        end = fr + self.ctxN + self.seqN
        padB = padE = 0
        if beg < 0:
            padB = -beg
            beg = 0
        if end > frameN:
            padE = end - frameN
            end = frameN
        buf = self.h5file[spk+'/'+uid+'/logmel'][beg:end,:]
        logmel = np.pad(buf,((padB,padE),(0,0)),'edge')
        # this is special-purpose (bad) but fast (good)
        delta = logmel[2:,:] - logmel[:-2,:]
        ddelta = delta[2:,:] - delta[:-2,:]
        rep = np.broadcast_to(ivec,(fmllr.shape[0],ivec.shape[0]))
        out = np.concatenate((rep,fmllr,logmel[2:-2,:],delta[1:-1,:],ddelta),axis=1)
        return out, lab

    def nonoverlapping(self):
        """
        Generate nonoverlapping windows on each utterance, quantizing
        to self.seqN
        """
        retL = []
        breakL = self.keyL[:] + [len(self)]
        for p in range(len(self.keyL)):
            retL.extend(range(breakL[p],breakL[p+1],self.seqN))
        return retL

    def saveIndex(self,indexFile):
        with open(indexFile,'wb') as idxF:
            pickle.dump(self.len_,idxF,pickle.HIGHEST_PROTOCOL)
            pickle.dump(self.keyL,idxF,pickle.HIGHEST_PROTOCOL)
            pickle.dump(self.segL,idxF,pickle.HIGHEST_PROTOCOL)
        return
