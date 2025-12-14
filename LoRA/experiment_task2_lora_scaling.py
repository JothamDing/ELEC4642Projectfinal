"""
Experiment Task 2: Scaling LoRA weight matrices
Test different LoRA scale values (0.0, 0.1, 0.2, ..., 2.0)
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
output_dir = 'output/task2_lora_scaling_experiment'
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

# Fixed random seed for fair comparison
fixed_seed = 42
generator = torch.Generator(device="cuda").manual_seed(fixed_seed)

# Test different LoRA scale values
# scale=0 means no LoRA effect, scale=1 means full LoRA, scale>1 means amplified LoRA
scale_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 1.8, 2.0]

print(f"\nGenerating images with {len(scale_values)} different LoRA scale values...")
print(f"Fixed random seed: {fixed_seed}")
print(f"Output directory: {output_dir}")
print("-" * 60)

for i, scale in enumerate(scale_values, 1):
    print(f"[{i}/{len(scale_values)}] Generating with LoRA scale={scale}...")
    
    # Reset generator for each iteration to maintain consistency
    generator = torch.Generator(device="cuda").manual_seed(fixed_seed)
    
    output = pipe(
        prompt=prompt,
        negative_prompt=neg_prompt,
        strength=0.8,
        guidance_scale=9.0,
        controlnet_conditioning_scale=0.7,
        num_inference_steps=50,
        image=init_image,
        cross_attention_kwargs={"scale": scale},
        control_image=canny_image,
        generator=generator,
    ).images[0]
    
    output_path = os.path.join(output_dir, f'lora_scale_{scale:.1f}.png')
    output.save(output_path)
    print(f"  Saved: {output_path}")

print("\n" + "=" * 60)
print(f"Task 2 Complete! Generated {len(scale_values)} images.")
print(f"All images saved to: {output_dir}")
print("=" * 60)

# Save experiment info
info_path = os.path.join(output_dir, 'experiment_info.txt')
with open(info_path, 'w') as f:
    f.write("Experiment Task 2: LoRA Weight Scaling\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"LoRA Model: {lora_path}\n")
    f.write(f"Base Model: {sd_path}\n")
    f.write(f"Input Image: {img_path}\n")
    f.write(f"Fixed Random Seed: {fixed_seed}\n\n")
    f.write(f"Prompt: {prompt}\n\n")
    f.write(f"Negative Prompt: {neg_prompt}\n\n")
    f.write("Fixed Parameters:\n")
    f.write(f"  - strength: 0.8\n")
    f.write(f"  - guidance_scale: 9.0\n")
    f.write(f"  - controlnet_conditioning_scale: 0.7\n")
    f.write(f"  - num_inference_steps: 50\n")
    f.write(f"  - random_seed: {fixed_seed}\n\n")
    f.write("LoRA Scale Values Tested:\n")
    f.write(f"  {scale_values}\n\n")
    f.write("Interpretation:\n")
    f.write("  - scale = 0.0: No LoRA effect (base model only)\n")
    f.write("  - scale = 0.1-0.9: Partial LoRA effect\n")
    f.write("  - scale = 1.0: Full LoRA effect (default)\n")
    f.write("  - scale > 1.0: Amplified LoRA effect\n")

print(f"\nExperiment info saved to: {info_path}")

# Optional: Create a comparison grid
try:
    print("\nCreating comparison grid...")
    from PIL import ImageDraw, ImageFont
    
    # Create a grid layout
    images_per_row = 5
    num_rows = (len(scale_values) + images_per_row - 1) // images_per_row
    
    # Load all generated images
    generated_images = []
    for scale in scale_values:
        img_path = os.path.join(output_dir, f'lora_scale_{scale:.1f}.png')
        img = Image.open(img_path)
        generated_images.append((scale, img))
    
    # Calculate grid dimensions
    img_width, img_height = generated_images[0][1].size
    label_height = 40
    cell_width = img_width
    cell_height = img_height + label_height
    
    grid_width = images_per_row * cell_width
    grid_height = num_rows * cell_height
    
    # Create grid image
    grid = Image.new('RGB', (grid_width, grid_height), 'white')
    
    for idx, (scale, img) in enumerate(generated_images):
        row = idx // images_per_row
        col = idx % images_per_row
        
        x = col * cell_width
        y = row * cell_height
        
        # Paste image
        grid.paste(img, (x, y + label_height))
        
        # Draw label
        draw = ImageDraw.Draw(grid)
        label = f"scale={scale:.1f}"
        
        # Calculate text position (centered)
        bbox = draw.textbbox((0, 0), label)
        text_width = bbox[2] - bbox[0]
        text_x = x + (cell_width - text_width) // 2
        text_y = y + 10
        
        draw.text((text_x, text_y), label, fill='black')
    
    grid_path = os.path.join(output_dir, 'comparison_grid.png')
    grid.save(grid_path)
    print(f"Comparison grid saved to: {grid_path}")
    
except Exception as e:
    print(f"Could not create comparison grid: {e}")
    print("Individual images are still available in the output directory.")
