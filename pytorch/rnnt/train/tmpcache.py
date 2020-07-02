"""Cache files on /tmp and clean up on exit."""
import atexit
import logging
import os
import shutil

class TmpCache(object):
    def __init__(self):
        self.fileL = list()
        self.cacheDir = '/tmp'
        self.pid = os.getpid()
        self.logger = logging.getLogger(__name__)
        #atexit.register(self.cleanup)

    def cache(self,file_):
        dst = os.path.join(self.cacheDir,'%s_%s'%(self.pid,os.path.basename(file_)))
        self.fileL.append(dst)
        self.logger.debug('Caching %s in %s'%(file_,dst))
        shutil.copyfile(file_,dst)
        self.logger.debug('Cached %s in %s'%(file_,dst))
        return dst

    def cleanup(self):
        for file_ in self.fileL:
            self.logger.debug('Cleaning up %s'%(file_))
            os.remove(file_)
