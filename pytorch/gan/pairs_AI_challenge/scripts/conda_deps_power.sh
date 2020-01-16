set -ex
source /usr/local/ANACONDA3/etc/profile.d/conda.sh
conda create -py ~/conda_env/pairs python=3.6
conda activate /mnt/glusterfs/GVolDist1/userhomes/ruizhang/conda_env/pairs

# conda install -c pytorch -y pytorch torchvision  # add cuda90 if CUDA 9
## install pytorch and torchvision


#After initializing your python 3.6 environment (as per previous mail)

pip install -U pip webob setuptools numpy  pyyaml typing     #// needed to import numpy
pip install pillow

mkdir /tmp/P3_ENV    #// building in /tmp is much faster
cd /tmp/P3_ENV
git clone https://github.com/pytorch/pytorch
cd pytorch/
git checkout v1.1.0
git submodule update --init
python setup.py install


## install torchvision

git clone https://github.com/pytorch/vision.git
cd vision/
git checkout v0.2.2
python setup.py install

## install cython
pip install Cython

## install scipy


conda install -c conda-forge -y pandas numpy matplotlib requests pytz pyyaml setuptools cmake cffi typing visdom dominate shapely imageio # scipy=1.2.1 mkl mkl-include 
pip install jupyter
conda install -y nb_conda
conda install -c conda-forge -y jupyter_contrib_nbextensions # collapsing of code, and TOC generation
conda install -c conda-forge -y jupyter_nbextensions_configurator
conda install -y ipykernel

