import torch
import itertools
from util.image_pool import ImagePool
from .base_model import BaseModel
from . import networks
import queue 
from .UNet import defineUNet
from util.map_loss import map_fea_loss, map_iou, get_f1_metrics

"""
python train.py --dataroot /data/rui/PAIRS_AI/ \
                              --gpu_ids 1 \
                              --name spacenet_unet \
                              --data_type pairs \
                              --model unet \
                              --input_nc 3 --output_nc 3 \
                              --display_ncols 2 \
                              --preprocess None --no_flip \
                              --checkpoints_dir /data/rui/checkpoints/ \
                              --display_port 8098 
"""


class UnetModel(BaseModel):
    """
    This class implements the CycleGAN model, for learning image-to-image translation without paired data.

    The model training requires '--dataset_mode unaligned' dataset.
    By default, it uses a '--netG resnet_9blocks' ResNet generator,
    a '--netD basic' discriminator (PatchGAN introduced by pix2pix),
    and a least-square GANs objective ('--gan_mode lsgan').

    CycleGAN paper: https://arxiv.org/pdf/1703.10593.pdf
    """
    @staticmethod
    def modify_commandline_options(parser, is_train=True):
        """Add new dataset-specific options, and rewrite default values for existing options.

        Parameters:
            parser          -- original option parser
            is_train (bool) -- whether training phase or test phase. You can use this flag to add training-specific or test-specific options.

        Returns:
            the modified parser.

       """
        
        parser.add_argument('--map_fea',  default=['road,house'], help='the map feature used in map feature loss computation, support road and house for now')
        return parser

    def __init__(self, opt):
        """Initialize the Unet class.

        Parameters:
            opt (Option class)-- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseModel.__init__(self, opt)
        # specify the training losses you want to print out. The training/test scripts will call <BaseModel.get_current_losses>
        self.loss_names = ['G_A']
        # specify the validation and testing errors
        self.err_names = ['house_iou', 'road_iou', 'tp', 'fp', 'fn', 'precision', 'recall', 'f1']
        self.map_fea = opt.map_fea
        
        # specify the images you want to save/display. The training/test scripts will call <BaseModel.get_current_visuals>
        visual_names_A = ['real_A', 'fake_B']
        visual_names_B = ['real_B', 'fake_B']
       
        self.visual_names = visual_names_A + visual_names_B  # combine visualizations for A and B
        
        if not self.isTrain:
            self.visual_names += ['F1_fig'] 
        # specify the models you want to save to the disk. The training/test scripts will call <BaseModel.save_networks> and <BaseModel.load_networks>.
        print(self.visual_names)
        if self.isTrain:
            self.model_names = ['G_A']
        else:  # during test time, only load Gs
            self.model_names = ['G_A']
        # define networks (both Generators and discriminators)
        # The naming is different from those used in the paper.
        # Code (vs. paper): G_A (G), G_B (F), D_A (D_Y), D_B (D_X)
#         self.netG_A = networks.define_G(opt.input_nc, opt.output_nc, opt.ngf, opt.netG, opt.norm, opt.spectral_norm,
#                                         not opt.no_dropout, opt.init_type, opt.init_gain, self.gpu_ids)
        self.netG_A = defineUNet(opt.input_nc, opt.output_nc, init_type=opt.init_type, init_gain=opt.init_gain, 
                                 gpu_ids=self.gpu_ids)

        if self.isTrain:
                      
            self.fake_B_pool = ImagePool(opt.pool_size)  # create image buffer to store previously generated images
            # define loss functions
            self.criterion = torch.nn.L1Loss()
            # initialize optimizers; schedulers will be automatically created by function <BaseModel.setup>.
            self.optimizer_G = torch.optim.Adam(itertools.chain(self.netG_A.parameters()), lr=opt.lr, betas=(opt.beta1, 0.999))
            self.optimizers.append(self.optimizer_G)

    def compute_errors(self):
        self.err_house_iou, self.err_road_iou = map_iou(self.fake_B, self.real_B, self.map_fea) 
        self.err_tp, self.err_fp, self.err_fn, self.err_precision, self.err_recall, self.err_f1, self.F1_fig = get_f1_metrics(self.fake_B, self.real_B, self.map_fea) 

        
    def get_lrs(self):
        self.lrs = {'lr_G': self.optimizer_G.param_groups[0]['lr']
                    }
        return self.lrs

    def set_input(self, input):
        """Unpack input data from the dataloader and perform necessary pre-processing steps.

        Parameters:
            input (dict): include the data itself and its metadata information.

        The option 'direction' can be used to swap domain A and domain B.
        """
        AtoB = self.opt.direction == 'AtoB'
        self.real_A = input['A' if AtoB else 'B'].to(self.device)
        self.real_B = input['B' if AtoB else 'A'].to(self.device)
        
        self.image_paths = input['A_paths' if AtoB else 'B_paths']

    def forward(self):
        """Run forward pass; called by both functions <optimize_parameters> and <test>."""
        self.fake_B = self.netG_A(self.real_A)  # G_A(A)
            
    def backward_G(self):
        """Calculate the loss for generators G_A and G_B"""
        
      # GAN loss D_A(G_A(A))
        self.loss_G_A = self.criterion(self.fake_B, self.real_B)
        
        self.loss_G_A.backward()

    def optimize_parameters(self):
        """Calculate losses, gradients, and update network weights; called in every training iteration"""
        # forward
        self.forward()      # compute fake images and reconstruction images.
        
        # G_A and G_B
        self.optimizer_G.zero_grad()  # set G_A and G_B's gradients to zero
        self.backward_G()             # calculate gradients for G_A and G_B
        self.optimizer_G.step()       # update G_A and G_B's weights
        
        
        