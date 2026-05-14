# Satellite Imagery Super-Resolution

This repository chronicles the journey of developing a Deep Learning model to perform Super-Resolution (SR) on satellite imagery, specifically aiming to upscale 10m/40m resolution imagery to higher fidelity. 

The project evolved through several phases, adapting to hardware constraints and architectural limitations before arriving at a successful, state-of-the-art Generative Adversarial Network (GAN) approach.

---

## Phase 1: The Data Hurdle (SEN2VENµS vs EuroSAT)

### Initial Attempt: SEN2VENµS Dataset
The project initially targeted the **SEN2VENµS** dataset, a massive collection of paired Sentinel-2 (10m) and VENµS (5m) images. 
* **The Problem**: The dataset was practically impossible to train on local hardware (HP OmniBook X with Intel Core Ultra 7). The enormous storage requirements (hundreds of gigabytes) and heavy memory footprint for data loading caused immediate out-of-memory (OOM) errors and storage bottlenecks.

### The Pivot: EuroSAT Dataset
To ensure rapid iteration and feasible training on an integrated GPU, we pivoted to the **EuroSAT** dataset. 
* **The Solution**: EuroSAT contains 27,000 carefully curated Sentinel-2 image patches (64x64). We simulated the super-resolution task by synthetically downsampling the images by a factor of 4x (to simulate 40m resolution) and training the model to recover the original 10m resolution.

---

## Phase 2: The Diffusion Experiment

With the dataset secured, our first architectural approach was a **Diffusion Model**, inspired by recent breakthroughs in generative AI (like Stable Diffusion).

### Architecture
* **Backbone**: We implemented a lightweight **UNet** with time-embedding Residual Blocks.
* **Conditioning**: The Low-Resolution (LR) image was concatenated with the noisy image at the input layer to guide the denoising process.
* **Process**: The model was trained to predict the noise added to the High-Resolution (HR) image over 1000 timesteps using Mean Squared Error (MSE) loss.

### Results & Challenges
* **Computational Cost**: Even with optimizations, diffusion models require hundreds of forward passes (timesteps) just to generate a single image. Training on a laptop GPU was agonizingly slow.
* **Hallucinations**: The model struggled with *Structural Fidelity*. While it learned to generate realistic-looking satellite textures (e.g., sharp grass or building edges), it placed them in the wrong locations. For example, it would hallucinate a forest where a highway interchange existed. 
* **Metrics**: The Guided PSNR hovered around a very poor **19.15 dB**, confirming the model was inventing details rather than recovering them.

---

## Phase 3: The ESRGAN Solution (State-of-the-Art)

Realizing that Diffusion was too slow and undisciplined for this specific task, we pivoted to **ESRGAN** (Enhanced Super-Resolution Generative Adversarial Network), the industry standard for high-fidelity image restoration.

### The Architecture
We implemented a "Lite" version of ESRGAN tailored for Intel Arc hardware:

1. **The Generator (RRDBNet)**: 
   * Instead of standard convolutions, we used **Residual-in-Residual Dense Blocks (RRDB)**. These blocks lack Batch Normalization (which introduces artifacts in SR) and use dense connections to retain maximum high-frequency detail.
   * To fit local hardware, we optimized the network to a "Lite" configuration: 6 blocks, 32 features, and a growth channel of 16.

2. **The Discriminator**:
   * A VGG-style deep convolutional network trained to distinguish between the actual High-Resolution images and the Generator's "fakes."

### The Loss Functions (The Secret Sauce)
Instead of just relying on pixel differences, we used a tripartite loss function:
* **Pixel Loss (L1)**: Ensures basic color and shape accuracy.
* **Perceptual Loss (VGG19)**: We passed both the generated image and the truth through a pre-trained VGG19 network to compare their "feature maps." This forces the model to learn realistic textures.
* **Adversarial Loss (BCEWithLogitsLoss)**: The Discriminator penalizes the Generator if the image looks blurry or artificial.

### Hardware Optimization
To make training feasible on an **Intel Arc 140V GPU**, we utilized native PyTorch XPU support:
* Replaced CPU fallbacks with direct `xpu` device targeting.
* Implemented **Automatic Mixed Precision (AMP)** (`torch.amp.autocast('xpu')`), allowing the GPU to train using 16-bit floating-point math, doubling the training speed.

### Final Results
After just 30 epochs of training, ESRGAN delivered excellent results:
* **Speed**: Single-pass inference takes fractions of a second, compared to the minutes required for Diffusion.
* **Fidelity**: The hallucinations stopped. The model accurately reconstructed roads, buildings, and field boundaries.
* **Metrics**: We achieved an **Average PSNR of ~34.95 dB** and an **SSIM of ~0.86**, a massive mathematical and visual improvement over the baseline.

---

## Repository Structure
* `dataset.py`: EuroSAT data loader with synthetic downsampling logic.
* `model_sr.py`: The RRDBNet (Generator) and Discriminator architectures.
* `train_sr.py`: The ESRGAN training loop with XPU/AMP optimizations.
* `inference.py`: Script to generate SR images from trained checkpoints.
* `evaluate_and_export.py`: Generates the interactive HTML dashboard (`interactive_results.html`) and calculates PSNR/SSIM metrics.
