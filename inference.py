import torch
import matplotlib.pyplot as plt
from dataset import EuroSatDataset
from model_sr import RRDBNet
import numpy as np
from torchvision import transforms
import sys

def tensor_to_image(tensor):
    """Converts a normalized PyTorch tensor back to a numpy image for display."""
    image = tensor.cpu().squeeze().detach().float().numpy()
    # Un-normalize from [-1, 1] to [0, 1]
    image = (image * 0.5) + 0.5
    # Move channel to last dimension (C, H, W) -> (H, W, C)
    image = np.transpose(image, (1, 2, 0))
    # Clip just in case values slightly exceed [0, 1]
    image = np.clip(image, 0, 1)
    return image

def run_inference(checkpoint_path, num_samples=3):
    print("Loading model...")
    device = torch.device('xpu' if hasattr(torch, 'xpu') and torch.xpu.is_available() else 'cpu')
    
    # Initialize the "Lite" architecture used during training
    model = RRDBNet(nf=32, nb=6, gc=16).to(device)
    
    # Load the trained weights
    try:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.eval()
        print(f"Successfully loaded {checkpoint_path}")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        sys.exit(1)

    print("Loading dataset...")
    dataset = EuroSatDataset("EuroSAT_RGB", patch_size=64)
    
    # Set up the plot
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    plt.suptitle(f"Super-Resolution Results (ESRGAN)", fontsize=16)
    
    print(f"Generating {num_samples} samples...")
    for i in range(num_samples):
        # Grab a random sample from the dataset
        idx = np.random.randint(0, len(dataset))
        sample = dataset[idx]
        
        lr_tensor = sample['lr'].unsqueeze(0).to(device)
        hr_tensor = sample['hr']
        
        # Run the model
        with torch.no_grad():
            if device.type == 'xpu':
                with torch.amp.autocast('xpu'):
                    sr_tensor = model(lr_tensor)
            else:
                sr_tensor = model(lr_tensor)
                
        # Convert tensors to images
        lr_img = tensor_to_image(lr_tensor[0])
        sr_img = tensor_to_image(sr_tensor[0])
        hr_img = tensor_to_image(hr_tensor)
        
        # Plotting
        ax_lr, ax_sr, ax_hr = axes[i] if num_samples > 1 else axes
        
        ax_lr.imshow(lr_img)
        ax_lr.set_title("Input (Low-Res)")
        ax_lr.axis('off')
        
        ax_sr.imshow(sr_img)
        ax_sr.set_title("Model Result (SR)")
        ax_sr.axis('off')
        
        ax_hr.imshow(hr_img)
        ax_hr.set_title("Truth (High-Res)")
        ax_hr.axis('off')

    plt.tight_layout()
    plt.savefig("sr_results.png")
    print("Results saved as 'sr_results.png' in your workspace!")
    plt.show()

if __name__ == "__main__":
    # Default to epoch 30, but you can change this
    run_inference("esrgan_epoch_30.pth", num_samples=3)
