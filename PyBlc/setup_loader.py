from distutils.core import setup, Extension
import os

LocDir = os.environ['PWD']

module1 = Extension('pyblc',
                    sources = ['pyblc.c'],
                    library_dirs=[LocDir],
                    libraries=['pyblc'])

setup (name = 'pyblc',
       version = '0.1',
       description = 'BLC python extension',
       ext_modules = [module1])
