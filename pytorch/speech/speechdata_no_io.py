import bisect
import h5py
import logging
import numpy as np
import pickle
import torch.utils.data as data
import sys 
import time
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
    def __init__(self,h5file_str,seqN,indexFile=None):
        self.cachedLab=None
        self.cachedOut=None
        self.cachedFlag=False
        self.h5file = None
        self.h5file_str = h5file_str
        self.seqN = seqN
        self.ctxN = 2
        self.logger = logging.getLogger(__name__)
        self.initFlag = False
        if indexFile is not None:
            with open(indexFile,'rb') as idxF:
                self.len_ = pickle.load(idxF, encoding='latin1')
                self.keyL = pickle.load(idxF, encoding='latin1')
                self.segL = pickle.load(idxF, encoding='latin1')
        else:
            self.len_ = 0
            self.keyL = list()
            self.segL = list()
            _h5file = h5py.File(self.h5file_str, 'r')
            ##for spkG in self.h5file.itervalues():
            for spkG in _h5file.values():
                spk = spkG.name
                ##for name, elt in spkG.iteritems():
                for name, elt in spkG.items():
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
            _h5file.close()
        return

    def __len__(self):
        return self.len_

    def __getitem__(self, idx):
        if(self.initFlag == False):
            self.weizInit()
        if((self.cachedFlag != False)):
            return self.cachedOut, self.cachedLab
        if idx >= self.len_:
            raise IndexError
        _start = time.perf_counter()

        s= time.perf_counter()
        key = bisect.bisect(self.keyL, idx) - 1
        spk, uid = self.segL[key]
        fr = idx - self.keyL[key]
        e = time.perf_counter()
        #self.logger.debug("key time = {:.12f}s".format(e-s))

        s = time.perf_counter()
        ivec  = self.h5file[spk+'/ivec']
        e = time.perf_counter()
        #print("ivec sz", ivec.size)
        #self.logger.debug("ivec time = {:.12f}s".format(e-s))

        s = time.perf_counter()
        fmllr = self.h5file[spk+'/'+uid+'/fmllr'][fr:fr+self.seqN,:]
        #print("fmllr sz", fmllr.size)
        e = time.perf_counter()
        #self.logger.debug("fmllr time = {:.12f}s".format(e-s))

        s = time.perf_counter()
        lab   = self.h5file[spk+'/'+uid+'/lab'][0,fr:fr+self.seqN]
        e = time.perf_counter()
        #print("lab sz", lab.size)
        #self.logger.debug("lab time = {:.12f}s".format(e-s))

        s = time.perf_counter()
        frameN = self.h5file[spk+'/'+uid].attrs['frameN']
        e = time.perf_counter()
        #self.logger.debug("frameN time = {:.12f}s".format(e-s))

        s = time.perf_counter()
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
        #print("buf sz", buf.size)
        e = time.perf_counter()
        #self.logger.debug("buf time = {:.12f}s".format(e-s))
        
        s = time.perf_counter()
        logmel = np.pad(buf,((padB,padE),(0,0)),'edge')
        e = time.perf_counter()
        #self.logger.debug("logmel time = {:.12f}s".format(e-s))
        # this is special-purpose (bad) but fast (good)

        s = time.perf_counter()
        delta = logmel[2:,:] - logmel[:-2,:]
        ddelta = delta[2:,:] - delta[:-2,:]
        e = time.perf_counter()
        #self.logger.debug("delta time = {:.12f}s".format(e-s))

        s = time.perf_counter()
        rep = np.broadcast_to(ivec,(fmllr.shape[0],ivec.shape[0]))
        e = time.perf_counter()
        #print("rep sz", rep.size)
        #self.logger.debug("rep time = {:.12f}s".format(e-s))
        
        s = time.perf_counter()
        out = np.concatenate((rep,fmllr,logmel[2:-2,:],delta[1:-1,:],ddelta),axis=1)
        e = time.perf_counter()
        #self.logger.debug("concat time = {:.12f}s".format(e-s))

        #self.logger.debug("retrieve time ={:.12f}s".format(time.perf_counter() - _start))
        self.cachedFlag = True
        self.cachedLab = np.copy(lab)
        self.cachedOut = np.copy(out)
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

    def weizInit(self):
        self.h5file = h5py.File(self.h5file_str,'r')
        self.initFlag = True
