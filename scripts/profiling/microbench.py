import matplotlib.pyplot as  plt
import numpy as np
from matplotlib import rcParams
from matplotlib.ticker import MaxNLocator
import itertools
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from mpl_toolkits.axes_grid1.inset_locator import InsetPosition
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset
import sys
import os
start_iter=0
end_iter=0
def summarize_log(src):
    global start_iter
    global end_iter
    # step 1 get all the events that need to be processed
    with open(src) as fp:
        line = fp.readline()
        line=line.strip()
        events= line.split()
        num_events=len(events)
        print(events) # print all the events header

     # step 2 get whole data
     # #rows: #learners*#events
     # #cols: #iters
     # each cell is a measurement of (one event given learner) and (iter)
    print("---- mean across iterations ----")
    data = np.genfromtxt(src, skip_header=1)
    worldSize = data.shape[0]/num_events
    iters=data.shape[1]
    if(end_iter != 0):
        data=data[:,start_iter:end_iter+1]
    data_summary = np.mean(data, axis=1) # now each element in this vector is a mean of iters
    data_summary_matrix=np.reshape(data_summary, (int(num_events), int(worldSize))) # row: event_id, column: learner_id
    data_summary_matrix = data_summary_matrix.T # row: learner_id, column: event_id
    print(data_summary_matrix)
    print("----mean across learners ----")
    mean_across_learners= np.mean(data_summary_matrix, axis=0) # row vector, each column is the mean of overall 
    print(mean_across_learners)
    print("---- summation ----") 
    print(sum(mean_across_learners))

fig_size=plt.rcParams.get('figure.figsize')
# each event_split_arr is a Timer report, i.e., row is learner_id column is iter_id
def detail_log_each_event(event_split_arr, event_name, dst_dir):
    # step 1 save raw data to a file
    dst_log_filename = dst_dir+"/"+event_name+".log"
    np.savetxt(dst_log_filename, event_split_arr, fmt="%.5f")
    # step 2 grouped barplot
    dst_plot_filename = dst_dir+"/"+event_name+".pdf"
    worldSize=event_split_arr.shape[0]
    iter_num=event_split_arr.shape[1]
    barWidth=1.0/float(worldSize)*0.8
    positions = np.zeros((worldSize, iter_num))
    positions[0]=np.arange(iter_num)
    plt.figure(figsize=(fig_size[0]*iter_num/10, fig_size[0]))
    
    
    i=1
    while(i<worldSize):
        positions[i] = [x+barWidth for x in positions[i-1]]
        i = i+1
    i=0
    while(i<worldSize):
        plt.bar(positions[i], event_split_arr[i], width=barWidth, label="learner"+str(i))
        plt.xticks(positions[0])
        i=i+1
    event_mean_time = event_split_arr.mean();
    x1=0
    x2=positions[worldSize-1][iter_num-1]
    y1=event_mean_time
    y2=event_mean_time
    plt.plot([x1, x2], [y1,y2], 'k-')
    plt.grid()
    plt.ylabel('Running Time (sec)', fontweight='bold')
    plt.xlabel('Iteration', fontweight='bold')
    plt.xticks(positions[0], [int(x+start_iter) for x in positions[0]])
    #plt.legend()
    plt.savefig(dst_plot_filename)
    plt.title("mean_time (sec): " + str(event_mean_time), loc='center', fontsize=24, fontweight='bold')
    plt.close()
    

def detail_log(src):
    detail_dir = src+".details"
    os.system("mkdir -p " + detail_dir)    
    with open(src) as fp:
        line = fp.readline()
        line=line.strip()
        events= line.split()
        num_events=len(events)
        
    data = np.genfromtxt(src, skip_header=1)
    if(end_iter != 0):
        data=data[:,start_iter:end_iter+1]
    worldSize = data.shape[0]/num_events
    iters=data.shape[1]
    event_splits=np.split(data, num_events)
    event_idx = 0
    for event_split in event_splits:
        detail_log_each_event(event_split, events[event_idx], detail_dir)
        event_idx = event_idx + 1
        
        
    

if(len(sys.argv) ==4):
    start_iter=int(sys.argv[2])
    end_iter=int(sys.argv[3])
elif(len(sys.argv) !=2):
    print("python microbench.py src.log [start_iter] [end_iter]")
    sys.exit(-1)
src=sys.argv[1]
summarize_log(src)
detail_log(src)
