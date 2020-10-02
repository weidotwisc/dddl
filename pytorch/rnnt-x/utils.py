'''
utils.py    -   useful utilities

Kartik Audhkhasi, kaudhkha@us.ibm.com
'''
import atexit
import logging
import os
import shutil

class TmpCache(object):
    '''
    Cache files on /tmp and clean up on exit.
    '''
    def __init__(self):
        self.fileL = list()
        self.cacheDir = '/tmp'
        self.pid = os.getpid()
        self.logger = logging.getLogger(__name__)
        atexit.register(self.cleanup)

    def cache(self,file_):
        dst = os.path.join(self.cacheDir,'%s_%s'%(self.pid,os.path.basename(file_)))
        self.fileL.append(dst)
        self.logger.debug('Caching %s in %s'%(file_,dst))
        shutil.copyfile(file_,dst)
        return dst

    def cleanup(self):
        for file_ in self.fileL:
            self.logger.debug('Cleaning up %s'%(file_))
            os.remove(file_)

def typecast_string(s):
    '''
    Typecasts string into right type
    '''
    if s == 'True':
        return True
    elif s == 'False':
        return False
    else:
        constructors = [int, float, str]
        for constr in constructors:
            try:
                return constr(s)
            except ValueError:
                pass

def typecast_args(args):
    '''
    Convert args from strings to
    appropriate types
    '''
    for key in args:
        val = args[key]
        if ',' in val:
            val = val.split(',')
            val_new = []
            for v in val:
                val_new.append(typecast_string(v))
            args[key] = val_new
        else:
            args[key] = typecast_string(val)
    return args

def levenshtein(s1, s2):
    '''
    Levenshtein distance between two lists
    '''
    if len(s1) < len(s2):
        return levenshtein(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1 # j+1 instead of j since previous_row and current_row are one character longer
            deletions = current_row[j] + 1       # than s2
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]
