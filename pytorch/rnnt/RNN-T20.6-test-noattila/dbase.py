# -------------------------------------------------
# Attila Speech Recognition Toolkit
#
# Module  : Database
# Author  : Hagen Soltau
# Date    : 05/29/2004
# $Id: dbase.py,v 1.26 2013/10/15 14:21:48 hsoltau Exp $
#
# -------------------------------------------------

import os, gzip, misc, time

# ------------------------------------------
# Common directory access functions
# ------------------------------------------

def getDir(spk,root):
    d = os.path.sep
    return root + d + spk[0:3] + d +  spk[3:6] + d

def getWebDir(spk,root):
    d = os.path.sep
    return root + d + spk[0:3] + d +  spk[3:6] + d +  spk[6:8] + d

def getBNDir(spk,root):
    d = os.path.sep
    s = spk.zfill(12)
    return root + d + s[3:7] + d +  s[7:11] + d

def getH4Dir(spk,root):
    d = os.path.sep
    return root + d + spk[:8] + d

def getFlatDir(spk,root):
    return root

# ------------------------------------------
# DBase
# ------------------------------------------

class DB:
    def __init__(self,sep='#',dirFn=getDir):
        self.mode  = 'speaker'
        self.sep   = sep
        self.dirFn = dirFn
        self.clear()
        
    def clear(self):
        self.spkA  = {}
        self.uttA  = {}
        self.keyL  = []
        self.keyX  = -1

    def init(self,dbFile,mode='speaker',useDispatcher=False,jid=0,jnr=1,jobid='',chunkSize=50,cfg=None):
        self.clear()
        self.mode      = mode
        self.jid       = jid
        self.jnr       = jnr
        self.itr       = 0
        self.chunkSize = chunkSize
        if useDispatcher:
            self.dc = dispatcher.Client(dbFile,self.sep,cfg.dispatcherAddress,self.mode,jobid,clientMin=jnr)
        else:
            self.read(dbFile)
            self.split(jid,jnr)
        return

    def reinit(self,reinitDispatcher=False,verbose=False):
        if not (hasattr(self,'dc') and reinitDispatcher):
            self.keyX = -1
            return
        if hasattr(self,'dc'):
            a = time.time()
            self.itr += 1
            # use syncData to make sure all jobs are ready for reinit
            dummy = FVector()
            misc.syncData([dummy],self.jid,self.jnr,itr="db.%d.0"%self.itr,verbose=verbose)
            # only one job should call reinit
            if self.jid == 0:
                self.dc.reinit()
            # use syncData to make sure that dispatcher is ready for all clients
            misc.syncData([dummy],self.jid,self.jnr,itr="db.%d.1"%self.itr,verbose=verbose)
            self.dc.done = False
            self.clear()
            a = time.time()-a
            misc.info('DB','reinit','jid= %d jnr= %d itr= %d time= %3.2f sec'%(self.jid,self.jnr,self.itr-1,a))
             
    def __iter__(self):
        return self
    
    def __next__(self):
        self.keyX += 1
        if hasattr(self,'dc') and self.keyX >= len(self.keyL):
            seglist = self.dc.getChunk(self.chunkSize)
            self.loadSegList(seglist)
        if self.keyX >= len(self.keyL):
            self.keyX = -1          
            raise StopIteration
        else:
            return self.keyL[self.keyX]

    def read(self,name):       
        if len(name) > 3 and name[-3:] == '.gz':
            f = gzip.open(name,mode='rt')
        else:
            f = open(name)
        self.loadSegList(f)
        misc.info('DB','read','open %s spkN= %d utt= %d mode= %s'%(name,len(list(self.spkA.keys())),len(list(self.uttA.keys())),self.mode))
        return self.keyL

    def loadSegList(self,seglist):
        for l in seglist:
            if isinstance(l,str):
                lst = l.split()
            else:
                lst = l[:]
            spk = lst[0]
            if self.sep in lst[0] or self.sep in lst[1]:
               misc.error('DB','loadSegList','invalid name (sep= %s) at line %s'%(self.sep,l))
               raise RuntimeError('Invalid delimiter in db file.')
            if spk not in self.spkA:
                self.spkA[spk] = []
                if self.mode == 'speaker':
                    self.keyL.append(spk)
            utt = spk+self.sep+lst[1]
            self.spkA[spk].append(utt)
            self.uttA[utt] = lst[2:]
            if self.mode == 'utterance':
                self.keyL.append(utt)
        return

    def split(self,jid,jnr):
        keyN = len(self.keyL)
        size = float(keyN)/jnr
        beg  = int(jid*size)
        end  = int((jid+1)*size)
        if jid == jnr-1:
           end = keyN
        self.keyL = self.keyL[beg:end]
        misc.info('DB','split','keyN= %d beg= %d end= %d'%(keyN,beg,end))
        return self.keyL
        
    def getSpk(self,utt):
        return utt.split(self.sep)[0]

    def getUID(self,utt):
        return utt.split(self.sep)[1]

    def getUtts(self,spk):
        if isinstance(spk, str):
            return self.spkA[spk]
        else:
            return [utt for s in spk for utt in self.spkA[s]]

    def getFile(self,utt):
        return self.uttA[utt][0]

    def getChannel(self,utt):
        return int(self.uttA[utt][1])

    def getFrom(self,utt):
        return float(self.uttA[utt][2])

    def getTo(self,utt):
        return float(self.uttA[utt][3])

    def getDir(self,spk,root='',createDir=False):
        mydir = self.dirFn(spk,root)
        if mydir:
            mydir = os.path.normpath(mydir)
        if createDir:
            misc.makeDir(mydir)
        return mydir+os.path.sep
