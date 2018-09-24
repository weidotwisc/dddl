from torch.utils.ffi import create_extension
ffi = create_extension(
name='_ext.c_side',
headers='c_side.h',
sources=['c_side.c'],
include_dirs=['/home/weiwisc/install/include'],
library_dirs=['/home/weiwisc/install/lib','/home/weiwisc/install/lib64'],
extra_compile_args=['-std=c99'],
with_cuda=True
)
ffi.build()
