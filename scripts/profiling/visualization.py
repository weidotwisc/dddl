import matplotlib.pyplot as  plt
import numpy as np
from matplotlib import rcParams
from matplotlib.ticker import MaxNLocator
import itertools
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.axes_grid1.inset_locator import InsetPosition
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset


#@param ax axis to plot
#@param src source file
#@param dst output file
#@param id of the plot
#@param title of the plot
def myplot(ax, src, dst, id, title, legendLoc=0):
    data=np.loadtxt(src)
    totaltime=data[:,0]
    pulltime = data[:,1]
    pushtime = data[:,2]
    cntime = data[:,3]
    computetime = data[:,4]
    print(np.mean(pulltime))
    print(np.mean(pushtime))
    print(np.mean(cntime))
    print(np.mean(computetime))
    print(np.mean(totaltime))
    iters=np.arange(1, data.shape[0]+1, 1)
    #ax.stackplot(iters, pulltime, pushtime, cntime, computetime, 
    #              colors=['red','green', 'blue','black'],alpha=0.6, labels=['pull', 'push','cnt','compute'], 
     #             edgecolor='none')
    ax.stackplot(iters, computetime, 
                  colors=['black'],alpha=0.6, labels=['compute'], 
                  edgecolor='none')
    plt.savefig(dst)
    
    
fig, axes = plt.subplots(nrows=1, ncols=1, sharex=False, sharey=True, figsize=(24,8), squeeze=False)
myplot(axes[0][0], './res92/epoch_0_r2.log', './tmp.pdf', 0,'tmp')
    