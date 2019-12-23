import sys

import utils

from parameters import *
from trainer_weiz import Trainer
import cfg
import os

if __name__ == '__main__':
    #os.environ['CUDA_VISIBLE_DEVICES']='6,7'
    config = get_parameters()
    config.command = 'python ' + ' '.join(sys.argv)
    print(config)
    # step 1 weiz 2019-12-23
    cfg.init(config.sync_mode)
    # end of step 1
    trainer = Trainer(config)
    trainer.train()
    utils.save_ckpt(trainer, final=True)
    cfg.finalize() # step 5 2019-12-23
