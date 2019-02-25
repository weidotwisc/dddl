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
def mysubplot(ax, src, dst, id, title, legendLoc=0):
    data=np.loadtxt(src)
    totaltime=data[:,0]
    pulltime = data[:,1]
    pushtime = data[:,2]
    cntime = data[:,3]
    computetime = data[:,4]
    #real_title="{t}: \npull mean: {pull:.4f}s  push mean:{push:.4f}s \n compute mean:{compute:.4f}s total mean:{total:.4f}s".format(t=title,
    #pull=np.mean(pulltime),push=np.mean(pushtime),compute=np.mean(computetime), total=np.mean(totaltime))
    real_title="r{t}: per iter {x:.4f}s, total {y:.4f}s".format(t=id, x=np.mean(totaltime), y=np.sum(totaltime))
    iters=np.arange(1, data.shape[0]+1, 1)
    lab1="pull:{x:.4f}s".format(x=np.mean(pulltime))
    lab2="push:{x:.4f}s".format(x=np.mean(pushtime))
    lab3="compute:{x:.4f}s".format(x=np.mean(computetime))
    ax.stackplot(iters, pulltime, pushtime, computetime, 
                  colors=['red','green', 'blue'],alpha=0.6, labels=[lab1, lab2, lab3], 
                  edgecolor='none')
    ax.set_title(real_title)
    #ax.stackplot(iters, computetime, 
      #            colors=['black'],alpha=0.6, labels=['compute'], 
        #          edgecolor='none')
    leg = ax.legend(loc=legendLoc, fancybox=True, framealpha=0.5)
    

def myplot(src, dst, nRows=4, nCols=4):
    
    fig, axes = plt.subplots(nrows=nRows, ncols=nCols, sharex=True, sharey=True, figsize=(24,16), squeeze=False)
    fig.suptitle(src)
    id=0
    for i in xrange(nRows):
        for j in xrange(nCols):
            print(i,j)      
            realsrc='./'+src+'/epoch_0_r'+str(id)+'.log'
            title="learner r"+str(id)
            mysubplot(axes[i][j], realsrc, './tmp.pdf', id, title)
            id = id+1
    
    plt.savefig(dst)
    plt.close()

# src="sync8"
# myplot(src, src+".pdf")
# src="sync16_base"
# myplot(src, src+".pdf")
# src="sync16_simd"
# myplot(src, src+".pdf")
# src="sync16_nogossipy"
# myplot(src, src+".pdf")
# src="sync16_nooptim_nogossipy"
# myplot(src, src+".pdf")
# src="sync16_nooptim_pullnomtx_nogossipy"
# myplot(src, src+".pdf")
# src="sync16_nooptim_pullnomtx_gossipy"
# myplot(src, src+".pdf")

src="f48_32nodes_bs4096_swb2000"
myplot(src, src+".pdf", 8, 4)
