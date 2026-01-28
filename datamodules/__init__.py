import os

from .data import ImageMaskDataset
from torch.utils.data import DataLoader

class SSNDataModule():
    def __init__(
            self,
            root,
            config,
            normalize
        ):
        self.train_data: ImageMaskDataset
        self.test_data: ImageMaskDataset
        self.train_dataloader: DataLoader
        self.test_dataloader: DataLoader

        self.root = root
        self.config = config
        self.normalize = normalize,
        self.image_size = tuple(config['model_inp_img'])

    def setup(self):
        self.train_data = ImageMaskDataset(
            self.root,
            "train",
            image_size=self.image_size,
            normalize = True,
        )
        self.test_data = ImageMaskDataset(
            self.root,
            "test",
            image_size=self.image_size,
            normalize = True,
        )

        self.train_dataloader = DataLoader(
            self.train_data,
            batch_size= self.config['batch'],
            shuffle= True,
            num_workers=self.config['num_workers']
        )
        self.test_dataloader = DataLoader(
            self.test_data,
            batch_size= self.config['batch'],
            shuffle= True,
            num_workers=self.config['num_workers']
        )



    