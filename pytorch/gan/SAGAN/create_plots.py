import re

import matplotlib.pyplot as plt

file_name = 'fid.txt'
itr = []
FID = []
IS = []
with open(file_name) as f:
    lines = f.readlines()

    for line in lines:
        tmp = re.findall(r'-?\d+\.?\d*', line)
        res = list(map(float, tmp))
        itr.append(int(res[0]))
        FID.append(res[-1])
        IS.append(res[1])
     
    fig_loss, ax_loss = plt.subplots(2,1, figsize=(3,6))
    ax_loss[0].set_title('Sim Grad Adam Inception Score')
    ax_loss[1].set_title('FID')
    ax_loss[0].plot([i for i in itr], IS)
    ax_loss[1].plot([i for i in itr], FID)
    fig_loss.tight_layout()
    fig_loss.savefig('FID_graph.png', bbox_inches='tight')
