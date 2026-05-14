import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models
from dataset import EuroSatDataset
from model_sr import RRDBNet, Discriminator
import os
from tqdm import tqdm

class PerceptualLoss(nn.Module):
    def __init__(self, device):
        super(PerceptualLoss, self).__init__()
        vgg = models.vgg19(weights='DEFAULT').features[:35].eval().to(device)
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.criterion = nn.L1Loss()

    def forward(self, sr, hr):
        vgg_sr = self.vgg(sr)
        vgg_hr = self.vgg(hr)
        return self.criterion(vgg_sr, vgg_hr)

def train_gan():
    # CONFIGURATION
    EURO_SAT_PATH = "EuroSAT_RGB"
    BATCH_SIZE = 16
    EPOCHS = 20
    LR = 1e-4
    
    if torch.cuda.is_available():
        DEVICE = torch.device('cuda')
    elif hasattr(torch, 'xpu') and torch.xpu.is_available():
        DEVICE = torch.device('xpu')
    else:
        DEVICE = torch.device('cpu')
    
    print(f"Using device: {DEVICE}")

    # Dataset
    dataset = EuroSatDataset(EURO_SAT_PATH, patch_size=64)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Models (Using a "Lite" architecture for much faster training)
    netG = RRDBNet(nf=32, nb=6, gc=16).to(DEVICE)
    netD = Discriminator(nf=32).to(DEVICE)

    # Losses
    criterion_pixel = nn.L1Loss()
    criterion_gan = nn.BCEWithLogitsLoss()
    criterion_perceptual = PerceptualLoss(DEVICE)

    # Optimizers
    optG = optim.Adam(netG.parameters(), lr=LR, betas=(0.9, 0.999))
    optD = optim.Adam(netD.parameters(), lr=LR, betas=(0.9, 0.999))

    # AMP for speed
    scaler_g = torch.amp.GradScaler('xpu') if DEVICE.type == 'xpu' else None
    scaler_d = torch.amp.GradScaler('xpu') if DEVICE.type == 'xpu' else None

    for epoch in range(EPOCHS):
        netG.train()
        netD.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch in pbar:
            lr_imgs = batch['lr'].to(DEVICE)
            hr_imgs = batch['hr'].to(DEVICE)
            
            # --- Train Generator ---
            optG.zero_grad()
            
            if DEVICE.type == 'xpu':
                with torch.amp.autocast('xpu'):
                    sr_imgs = netG(lr_imgs)
                    
                    # Pixel Loss
                    l_pixel = criterion_pixel(sr_imgs, hr_imgs)
                    # Perceptual Loss
                    l_percep = 0.01 * criterion_perceptual(sr_imgs, hr_imgs)
                    # Adversarial Loss
                    pred_fake = netD(sr_imgs)
                    l_gan = 0.005 * criterion_gan(pred_fake, torch.ones_like(pred_fake))
                    
                    l_total = l_pixel + l_percep + l_gan
                
                scaler_g.scale(l_total).backward()
                scaler_g.step(optG)
                scaler_g.update()
            else:
                sr_imgs = netG(lr_imgs)
                l_pixel = criterion_pixel(sr_imgs, hr_imgs)
                l_percep = 0.01 * criterion_perceptual(sr_imgs, hr_imgs)
                pred_fake = netD(sr_imgs)
                l_gan = 0.005 * criterion_gan(pred_fake, torch.ones_like(pred_fake))
                l_total = l_pixel + l_percep + l_gan
                l_total.backward()
                optG.step()

            # --- Train Discriminator ---
            optD.zero_grad()
            
            if DEVICE.type == 'xpu':
                with torch.amp.autocast('xpu'):
                    # Real images
                    pred_real = netD(hr_imgs)
                    l_real = criterion_gan(pred_real, torch.ones_like(pred_real))
                    
                    # Fake images
                    pred_fake = netD(sr_imgs.detach())
                    l_fake = criterion_gan(pred_fake, torch.zeros_like(pred_fake))
                    
                    l_d = (l_real + l_fake) / 2
                
                scaler_d.scale(l_d).backward()
                scaler_d.step(optD)
                scaler_d.update()
            else:
                pred_real = netD(hr_imgs)
                l_real = criterion_gan(pred_real, torch.ones_like(pred_real))
                pred_fake = netD(sr_imgs.detach())
                l_fake = criterion_gan(pred_fake, torch.zeros_like(pred_fake))
                l_d = (l_real + l_fake) / 2
                l_d.backward()
                optD.step()

            pbar.set_postfix(G_loss=l_total.item(), D_loss=l_d.item())

        # Save Checkpoint
        if (epoch + 1) % 5 == 0:
            torch.save(netG.state_dict(), f"esrgan_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    train_gan()
