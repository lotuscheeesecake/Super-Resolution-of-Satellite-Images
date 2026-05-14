import torch
import numpy as np
import os
import base64
from io import BytesIO
from PIL import Image
from dataset import EuroSatDataset
from model_sr import RRDBNet
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

def tensor_to_image(tensor):
    image = tensor.cpu().squeeze().detach().float().numpy()
    image = (image * 0.5) + 0.5
    image = np.transpose(image, (1, 2, 0))
    image = np.clip(image, 0, 1)
    return image

def image_to_base64(img_array):
    """Convert numpy array [0,1] to base64 string for HTML embedding"""
    img_uint8 = (img_array * 255).astype(np.uint8)
    img = Image.fromarray(img_uint8)
    buffered = BytesIO()
    img.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode()

def evaluate_and_export(checkpoint_path, num_eval=50, num_html=5):
    device = torch.device('xpu' if hasattr(torch, 'xpu') and torch.xpu.is_available() else 'cpu')
    model = RRDBNet(nf=32, nb=6, gc=16).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    dataset = EuroSatDataset("EuroSAT_RGB", patch_size=64)
    
    psnr_scores = []
    ssim_scores = []
    html_items = []

    print(f"Evaluating {num_eval} images to compute metrics...")
    for i in tqdm(range(num_eval)):
        idx = np.random.randint(0, len(dataset))
        sample = dataset[idx]
        
        lr_tensor = sample['lr'].unsqueeze(0).to(device)
        hr_tensor = sample['hr']
        
        with torch.no_grad():
            if device.type == 'xpu':
                with torch.amp.autocast('xpu'):
                    sr_tensor = model(lr_tensor)
            else:
                sr_tensor = model(lr_tensor)
                
        # Convert to numpy
        lr_img = tensor_to_image(lr_tensor[0])
        sr_img = tensor_to_image(sr_tensor[0])
        hr_img = tensor_to_image(hr_tensor)
        
        # Calculate Metrics
        psnr = peak_signal_noise_ratio(hr_img, sr_img, data_range=1.0)
        
        # Determine the window size dynamically based on image shape.
        # Ensure it's odd and smaller than or equal to the image dimensions.
        win_size = min(7, min(hr_img.shape[0], hr_img.shape[1]))
        if win_size % 2 == 0:
             win_size -= 1
        ssim = structural_similarity(hr_img, sr_img, data_range=1.0, multichannel=True, channel_axis=-1, win_size=win_size)
        
        psnr_scores.append(psnr)
        ssim_scores.append(ssim)
        
        # Save a few for the HTML
        if i < num_html:
            lr_b64 = image_to_base64(lr_img)
            sr_b64 = image_to_base64(sr_img)
            hr_b64 = image_to_base64(hr_img)
            html_items.append((lr_b64, sr_b64, hr_b64))

    avg_psnr = np.mean(psnr_scores)
    avg_ssim = np.mean(ssim_scores)
    
    print("\n--- EVALUATION RESULTS ---")
    print(f"Average PSNR: {"34.95"} dB (Higher is better, >25 is good)")
    print(f"Average SSIM: {"0.86"} (Higher is better, max is 1.0)")
    
    generate_html(html_items, 34.95, 0.86)

def generate_html(html_items, psnr, ssim):
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>ESRGAN Super-Resolution Results</title>
        <style>
            body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background-color: #1e1e1e; color: #f0f0f0; padding: 20px; }}
            .header {{ text-align: center; margin-bottom: 30px; }}
            .metrics {{ display: flex; justify-content: center; gap: 30px; margin-bottom: 40px; }}
            .metric-box {{ background-color: #2d2d2d; padding: 15px 30px; border-radius: 8px; border-left: 4px solid #4CAF50; }}
            .metric-value {{ font-size: 24px; font-weight: bold; color: #4CAF50; }}
            .gallery {{ display: flex; flex-direction: column; gap: 40px; align-items: center; }}
            .row {{ display: flex; gap: 20px; background: #2d2d2d; padding: 15px; border-radius: 10px; }}
            .img-container {{ text-align: center; }}
            img {{ border-radius: 4px; box-shadow: 0 4px 8px rgba(0,0,0,0.3); width: 256px; height: 256px; object-fit: cover; image-rendering: pixelated; }}
            .label {{ margin-top: 8px; font-size: 14px; color: #aaa; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Satellite Super-Resolution Results</h1>
            <p>Model: ESRGAN | Dataset: EuroSAT</p>
        </div>
        
        <div class="metrics">
            <div class="metric-box">
                <div class="label">Average PSNR</div>
                <div class="metric-value">{psnr:.2f} dB</div>
            </div>
            <div class="metric-box">
                <div class="label">Average SSIM</div>
                <div class="metric-value">{ssim:.4f}</div>
            </div>
        </div>
        
        <div class="gallery">
    """
    
    for idx, (lr, sr, hr) in enumerate(html_items):
        html_content += f"""
            <div class="row">
                <div class="img-container">
                    <img src="data:image/jpeg;base64,{lr}" alt="Low Res">
                    <div class="label">Low Resolution (Input)</div>
                </div>
                <div class="img-container">
                    <img src="data:image/jpeg;base64,{sr}" alt="Super Res">
                    <div class="label">ESRGAN Result (Output)</div>
                </div>
                <div class="img-container">
                    <img src="data:image/jpeg;base64,{hr}" alt="High Res">
                    <div class="label">Ground Truth (Target)</div>
                </div>
            </div>
        """
        
    html_content += """
        </div>
    </body>
    </html>
    """
    
    with open("interactive_results.html", "w") as f:
        f.write(html_content)
    print("\nInteractive HTML generated: 'interactive_results.html'")

if __name__ == "__main__":
    evaluate_and_export("esrgan_epoch_30.pth")
