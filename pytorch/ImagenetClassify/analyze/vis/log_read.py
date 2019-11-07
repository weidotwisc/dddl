import os
from random import sample

def read_res(exp_folder, sample_epoch=50):

    '''Only pick 50 data points from each epoch'''

    res = {}

    f = open(os.path.join(exp_folder, 'log.txt'), 'r')
    for l in f:
        if not 'Epoch:' in l: continue
        l = l.split('\t')

        # parse epoch number
        epoch_l = l[0].split('[')
        epoch_base = int(epoch_l[-2].replace(']', ''))
        epoch_l = epoch_l[-1].replace(']', '')
        epoch_frac_a = float(epoch_l.split('/')[0])
        epoch_frac_b = float(epoch_l.split('/')[1])
        epoch_frac = epoch_frac_a/epoch_frac_b + epoch_base

        # parse loss
        # loss_l = l[3].replace('(', ' ').replace(')', '')
        # loss_l = float(loss_l.split()[-1])
        loss_l = float(l[3].split()[1])



        # parse accuracy
        # acc_l = l[4].replace('(', ' ').replace(')', '')
        # acc_l = float(acc_l.split()[-1])
        acc_l = float(l[4].split()[1])

        if not epoch_base in res:
            res[epoch_base] = {'epoch':[], 'acc':[], 'loss': []}

        else:
            res[epoch_base]['epoch'].append(epoch_frac)
            res[epoch_base]['acc'].append(acc_l)
            res[epoch_base]['loss'].append(loss_l)

    f.close()

    for ep in res:
        N = len(res[ep]['epoch'])
        if N > sample_epoch:
            # only sample a max of sample_epoch result from the list
            idx = list(range(N))
            idx = sorted(sample(idx, sample_epoch))

            res[ep]['epoch'] = [res[ep]['epoch'][x] for x in idx]
            res[ep]['acc'] = [res[ep]['acc'][x] for x in idx]
            res[ep]['loss'] = [res[ep]['loss'][x] for x in idx]

    return res