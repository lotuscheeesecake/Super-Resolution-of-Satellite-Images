import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
import glob
import numpy as np
import zipfile
import io

class EuroSatDataset(Dataset):
    """
    Dataset class for EuroSAT. 
    Supports both directory and ZIP file formats.
    Implements synthetic downsampling to simulate 10m -> 40m super-resolution.
    """
    def __init__(self, root_dir, patch_size=64, downsample_factor=4):
        self.root_dir = root_dir
        self.patch_size = patch_size
        self.downsample_factor = downsample_factor
        self.is_zip = root_dir.lower().endswith('.zip')
        
        if self.is_zip:
            with zipfile.ZipFile(self.root_dir, 'r') as z:
                # Filter out directories and keep only supported image files
                self.image_paths = [f for f in z.namelist() if f.lower().endswith(('.jpg', '.jpeg', '.tif', '.tiff'))]
        else:
            # Collect all image paths (assuming RGB version of EuroSAT)
            self.image_paths = glob.glob(os.path.join(root_dir, '**/*.jpg'), recursive=True)
            if not self.image_paths:
                self.image_paths = glob.glob(os.path.join(root_dir, '**/*.tif'), recursive=True)
            
        self.transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.image_paths)

    def _load_image(self, img_path):
        if self.is_zip:
            with zipfile.ZipFile(self.root_dir, 'r') as z:
                with z.open(img_path) as f:
                    img_data = f.read()
                    return Image.open(io.BytesIO(img_data)).convert('RGB')
        else:
            return Image.open(img_path).convert('RGB')

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        hr_image = self._load_image(img_path)
        
        # Center crop or random crop to ensure patch size
        hr_image = transforms.CenterCrop(self.patch_size)(hr_image)
        
        # Create LR image by downsampling
        lr_size = self.patch_size // self.downsample_factor
        lr_image = hr_image.resize((lr_size, lr_size), Image.BICUBIC)
        
        # Upscale back to HR size for the model (so LR and HR have same dimensions for UNet)
        lr_image = lr_image.resize((self.patch_size, self.patch_size), Image.BICUBIC)
        
        hr_tensor = self.transform(hr_image)
        lr_tensor = self.transform(lr_image)
        
        return {
            'lr': lr_tensor,
            'hr': hr_tensor
        }

if __name__ == "__main__":
    # Test the dataset
    # Point this to the ZIP file
    DATA_PATH = "EuroSAT_RGB.zip" 
    
    if os.path.exists(DATA_PATH):
        dataset = EuroSatDataset(DATA_PATH)
        print(f"Dataset loaded with {len(dataset)} images from {DATA_PATH}.")
        
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"LR shape: {sample['lr'].shape}")
            print(f"HR shape: {sample['hr'].shape}")
    else:
        print(f"Path {DATA_PATH} not found. Please ensure the EuroSAT ZIP file is in the workspace.")
