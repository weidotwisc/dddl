set -ex
conda create -yn pairs1 python=3.6
source activate pairs1
conda install -c pytorch -y pytorch torchvision  # add cuda90 if CUDA 9
conda install -c conda-forge -y pandas numpy scipy=1.2.1 matplotlib requests pytz pyyaml mkl mkl-include setuptools cmake cffi typing visdom dominate shapely imageio
conda install -y cudatoolkit=9.0
conda install -c conda-forge/label/broken -y opencv
pip install jupyter
conda install -y nb_conda
conda install -c conda-forge -y jupyter_contrib_nbextensions # collapsing of code, and TOC generation
conda install -c conda-forge -y jupyter_nbextensions_configurator
conda install -y ipykernel
