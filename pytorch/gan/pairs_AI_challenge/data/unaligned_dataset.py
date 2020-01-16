import os.path
from data.base_dataset import BaseDataset, get_transform
# from data.image_folder import make_dataset
from PIL import Image
import random
import importlib


class UnalignedDataset(BaseDataset):
    """
    This dataset class can load unaligned/unpaired datasets.

    It requires two directories to host training images from domain A '/path/to/data/trainA'
    and from domain B '/path/to/data/trainB' respectively.
    You can train the model with the dataset flag '--dataroot /path/to/data'.
    Similarly, you need to prepare two directories:
    '/path/to/data/testA' and '/path/to/data/testB' during test time.
    """

    def __init__(self, opt):
        """Initialize this dataset class.

        Parameters:
            opt (Option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions
        """
        BaseDataset.__init__(self, opt)
        if opt.data_type == 'image':
            loader = importlib.import_module("data.image_folder")
            convert=True
            
        elif opt.data_type == 'pairs':
            loader = importlib.import_module("data.pairs_loader")
            convert=False
        elif opt.data_type == 'deepglobe':
            loader = importlib.import_module("data.deepglobe_loader")
            convert=True
 
        self.dir_A = os.path.join(opt.dataroot, opt.phase + 'A')  # create a path '/path/to/data/trainA'
        self.dir_B = os.path.join(opt.dataroot, opt.phase + 'B')  # create a path '/path/to/data/trainB'

        self.loaderA = loader.Loader(self.dir_A, opt.input_nc, max_dataset_size=opt.max_dataset_size)
        self.loaderB = loader.Loader(self.dir_B, opt.input_nc, max_dataset_size=opt.max_dataset_size)
        
#         self.A_paths = sorted(self.loaderA.imgs) #.make_dataset(self.dir_A, opt.max_dataset_size))   # load images from '/path/to/data/trainA'
#         self.B_paths = sorted(self.loaderB.imgs) #.make_dataset(self.dir_B, opt.max_dataset_size))    # load images from '/path/to/data/trainB'
        self.A_size = self.loaderA.length  # get the size of dataset A
        self.B_size = self.loaderB.length  # get the size of dataset B
        btoA = self.opt.direction == 'BtoA'
        input_nc = self.opt.input_nc if btoA else self.opt.output_nc       # get the number of channels of input image
        output_nc = self.opt.output_nc if btoA else self.opt.input_nc      # get the number of channels of output image
        
        self.transform_A = get_transform(self.opt, grayscale=(input_nc == 1), convert=convert)
        self.transform_B = get_transform(self.opt, grayscale=(output_nc == 1), convert=convert)
        

    def __getitem__(self, index):
        """Return a data point and its metadata information.

        Parameters:
            index (int)      -- a random integer for data indexing

        Returns a dictionary that contains A, B, A_paths and B_paths
            A (tensor)       -- an image in the input domain
            B (tensor)       -- its corresponding image in the target domain
            A_paths (str)    -- image paths
            B_paths (str)    -- image paths
        """
        
        A_index = index % self.A_size  # make sure index is within then range
        if self.opt.serial_batches:   # make sure index is within then range
            B_index = index % self.B_size
        else:   # randomize the index for domain B to avoid fixed pairs.
            B_index = random.randint(0, self.B_size - 1)
        
        # apply image transformation
        A = self.transform_A(self.loaderA[A_index])
        B = self.transform_B(self.loaderB[B_index])

        return {'A': A, 'B': B, 'A_paths': self.loaderA.get_path(A_index), 'B_paths': self.loaderB.get_path(B_index)}

    def __len__(self):
        """Return the total number of images in the dataset.

        As we have two datasets with potentially different number of images,
        we take a maximum of
        """
        return max(len(self.loaderA), len(self.loaderB))
