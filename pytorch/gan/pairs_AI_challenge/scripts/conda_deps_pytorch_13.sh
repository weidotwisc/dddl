#!/bin/bash
set -ex
conda update -n base conda
conda config --add channels conda-forge
conda update --all

conda create -yn pt_13 python=3.6 -c conda-forge --strict-channel-priority 
source activate pt_13
conda install -c pytorch -y pytorch=1.3.0 torchvision  # add cuda90 if CUDA 9
conda install -c conda-forge -y gdal rasterio
conda install -c conda-forge -y pandas numpy scipy matplotlib requests pytz pyyaml mkl mkl-include setuptools cmake cffi typing visdom dominate shapely imageio scikit-image 
conda install -y cudatoolkit=10.1 
# pip install jupyter
# conda install -y nb_conda
# conda install -c conda-forge -y jupyter_contrib_nbextensions # collapsing of code, and TOC generation
# conda install -c conda-forge -y jupyter_nbextensions_configurator
# conda install -y ipykernel


