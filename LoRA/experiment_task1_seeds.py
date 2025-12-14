"""
Experiment Task 1: Generate images with different random seeds
Using fine-tuned Asuka LoRA model
"""

from diffusers import StableDiffusionControlNetImg2ImgPipeline, ControlNetModel
from PIL import Image
import cv2
import numpy as np
import torch
import os
from datetime import datetime

# Configuration
lora_path = 'ckpt/Azuka.safetensor'
sd_path = 'runwayml/stable-diffusion-v1-5'
controlnet_canny_path = 'lllyasviel/sd-controlnet-canny'

# Asuka-related prompt
prompt = 'masterpiece, best quality, 1girl, Asuka Langley Soryu, long orange hair, blue eyes, confident expression, plugsuit, red bodysuit, anime style, high quality, detailed'
neg_prompt = 'low quality, worst quality, normal quality, jpeg artifacts, extra fingers, mutated hands, poorly drawn hands, poorly drawn face, deformed, ugly, blurry, disfigured, out of focus, bad anatomy, bad proportions, text, signature, watermark, username, logo'

# Input image
img_path = 'inputImage/input4.jpg'

# Create output directory
output_dir = 'output/task1_seeds_experiment'
os.makedirs(output_dir, exist_ok=True)

# Load and prepare input image
print("Loading input image...")
init_image = Image.open(img_path).convert("RGB")
init_image = init_image.resize((512, 512))  # Square for better results
np_image = np.array(init_image)

# Generate canny edge image
print("Generating canny edge image...")
np_image_canny = cv2.Canny(np_image, 100, 200)
np_image_canny = np_image_canny[:, :, None]
np_image_canny = np.concatenate([np_image_canny, np_image_canny, np_image_canny], axis=2)
canny_image = Image.fromarray(np_image_canny)
canny_image.save(os.path.join(output_dir, 'canny_edge.png'))

# Load models
print("Loading models...")
controlnet = ControlNetModel.from_pretrained(controlnet_canny_path, torch_dtype=torch.float16)
pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
    sd_path, controlnet=controlnet, torch_dtype=torch.float16
)
pipe.load_lora_weights(lora_path)
pipe = pipe.to("cuda")

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {pipe.device}")

# Test different random seeds
seeds = [42, 123, 256, 512, 777, 1024, 2048, 3141, 8888, 9999]

print(f"\nGenerating images with {len(seeds)} different random seeds...")
print(f"Output directory: {output_dir}")
print("-" * 60)

for i, seed in enumerate(seeds, 1):
    print(f"[{i}/{len(seeds)}] Generating with seed={seed}...")
    
    generator = torch.Generator(device="cuda").manual_seed(seed)
    
    output = pipe(
        prompt=prompt,
        negative_prompt=neg_prompt,
        strength=0.8,
        guidance_scale=9.0,
        controlnet_conditioning_scale=0.7,
        num_inference_steps=50,
        image=init_image,
        cross_attention_kwargs={"scale": 1.0},
        control_image=canny_image,
        generator=generator,
    ).images[0]
    
    output_path = os.path.join(output_dir, f'seed_{seed}.png')
    output.save(output_path)
    print(f"  Saved: {output_path}")

print("\n" + "=" * 60)
print(f"Task 1 Complete! Generated {len(seeds)} images.")
print(f"All images saved to: {output_dir}")
print("=" * 60)

# Save experiment info
info_path = os.path.join(output_dir, 'experiment_info.txt')
with open(info_path, 'w') as f:
    f.write("Experiment Task 1: Random Seeds Variation\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"LoRA Model: {lora_path}\n")
    f.write(f"Base Model: {sd_path}\n")
    f.write(f"Input Image: {img_path}\n\n")
    f.write(f"Prompt: {prompt}\n\n")
    f.write(f"Negative Prompt: {neg_prompt}\n\n")
    f.write("Parameters:\n")
    f.write(f"  - strength: 0.8\n")
    f.write(f"  - guidance_scale: 9.0\n")
    f.write(f"  - controlnet_conditioning_scale: 0.7\n")
    f.write(f"  - num_inference_steps: 50\n")
    f.write(f"  - LoRA scale: 1.0\n\n")
    f.write(f"Seeds tested: {seeds}\n")

print(f"\nExperiment info saved to: {info_path}")
