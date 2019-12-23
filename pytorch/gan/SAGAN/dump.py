import sys

import utils

from parameters import *
from image_create import Trainer_dump
import os

if __name__ == '__main__':
    #os.environ['CUDA_VISIBLE_DEVICES']='6,7'
    config = get_parameters()
    config.command = 'python ' + ' '.join(sys.argv)
    print(config)
    trainer = Trainer_dump(config)
    trainer.dump()
    utils.save_ckpt(trainer, final=True)
