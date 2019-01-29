import matplotlib.pyplot as  plt
import numpy as np
from matplotlib import rcParams
import itertools
from matplotlib.ticker import MaxNLocator

#@param src, data file
#@param dst, save to file
#@param title of the plot
#@param sampleN number of parents
def myplot(ax, src,title, sampleN):
    
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    data=np.loadtxt(src)
    N=data.size
    gens=np.arange(1, N+1,1)
    elitismP=0.6
    ax.bar(gens,data/(sampleN*elitismP)*100, color='grey')
    ax.set_ylim(0,100)
    ax.set_xlim(0,N+1)
    ax.set_title(title, fontsize=24)
    plt.setp(ax.get_xticklabels(), fontsize=20)
    plt.setp(ax.get_yticklabels(), fontsize=20)
    

fig, axes = plt.subplots(nrows=1, ncols=4, sharex=False, sharey=True, figsize=(24,8))
# bn50
myplot(axes[0],'../data/bn50/offsprings_hist.txt',  'BN50/DNN', 100)
                        
#swb300
myplot(axes[1], '../data/swb300/offsprings_hist.txt', 'SWB300/LSTM', 100)

# cifar10
myplot(axes[2],'../data/cifar10/offsprings_hist.txt', 'CIFAR10/ResNet-20', 128)

#ptb
myplot(axes[3],'../data/ptb/hist_esgd2.txt', 'PTB/LSTM', 100)

fig.text(0.5, 0.04, 'Generation', ha='center', fontsize=28, va='center')
fig.text(0.06, 0.5, '% offsprings selected', fontsize=28, ha='center', va='center', rotation='vertical')


plt.savefig('hist_subplots.pdf')


