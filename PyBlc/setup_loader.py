from distutils.core import setup, Extension
import os
import numpy 
LocDir = os.environ['PWD']
dlcommDir = os.environ['DLCOMM_HOME']
dlcommInclDir = dlcommDir +'/include'
dlcommLibDir = dlcommDir + '/lib'
module1 = Extension('pyblc',
                    sources = ['pyblc.c'],
                    include_dirs=[dlcommInclDir, numpy.get_include()],
                    library_dirs=[LocDir, dlcommLibDir],
                    libraries=['pyblc', 'dlcomm'])

setup (name = 'pyblc',
       version = '0.1',
       description = 'BLC python extension',
       ext_modules = [module1])
