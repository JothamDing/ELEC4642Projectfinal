import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
from PIL import Image
import numpy as np
import os


@torch.no_grad()
def slerp(p0, p1, fract_mixing: float):
    """球面线性插值"""
    if p0.dtype == torch.float16:
        recast_to = 'fp16'
    else:
        recast_to = 'fp32'

    p0 = p0.double()
    p1 = p1.double()

    norm = torch.linalg.norm(p0) * torch.linalg.norm(p1)
    epsilon = 1e-7
    dot = torch.sum(p0 * p1) / norm
    dot = dot.clamp(-1+epsilon, 1-epsilon)

    theta_0 = torch.arccos(dot)
    sin_theta_0 = torch.sin(theta_0)
    theta_t = theta_0 * fract_mixing
    s0 = torch.sin(theta_0 - theta_t) / sin_theta_0
    s1 = torch.sin(theta_t) / sin_theta_0
    interp = p0*s0 + p1*s1

    if recast_to == 'fp16':
        interp = interp.half()
    elif recast_to == 'fp32':
        interp = interp.float()

    return interp


def lerp(p0, p1, fract_mixing: float):
    """线性插值"""
    return p0 * (1 - fract_mixing) + p1 * fract_mixing


def load_image(image_path, size=(512, 512)):
    """加载并预处理图像"""
    image = Image.open(image_path).convert('RGB')
    image = image.resize(size, Image.Resampling.LANCZOS)
    return image


@torch.no_grad()
def encode_image(pipeline, image):
    """将图像编码到latent space"""
    # 转换为tensor
    image_np = np.array(image).astype(np.float32) / 255.0
    image_np = image_np * 2.0 - 1.0  # 归一化到[-1, 1]
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
    image_tensor = image_tensor.to(pipeline.device, dtype=pipeline.vae.dtype)
    
    # 编码
    latent = pipeline.vae.encode(image_tensor).latent_dist.sample()
    latent = latent * pipeline.vae.config.scaling_factor
    
    return latent


def morph_between_images(
    image1_path: str,
    image2_path: str,
    prompt: str = "anime character face",
    n_frames: int = 10,
    output_path: str = "output/image_morph_unstable.gif",
    guidance_scale: float = 7.5,
    num_inference_steps: int = 30,
    seed: int = 42,
    interpolation: str = "slerp",
    strength: float = 0.5,
    unstable_mode: bool = True
):
    """在两个图像之间进行morph
    
    Args:
        unstable_mode: True时添加噪声并重建（不稳定），False时直接插值（较稳定）
    """
    print(f"Loading Stable Diffusion pipeline...")
    print(f"Unstable mode: {unstable_mode} (without LoRA)")
    
    # 清理GPU内存
    torch.cuda.empty_cache()
    
    sd_path = 'runwayml/stable-diffusion-v1-5'
    pipeline = StableDiffusionPipeline.from_pretrained(
        sd_path,
        torch_dtype=torch.float16
    ).to("cuda")
    
    pipeline.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
    
    # 启用内存优化
    pipeline.enable_attention_slicing()
    
    print(f"Loading images...")
    image1 = load_image(image1_path)
    image2 = load_image(image2_path)
    
    print(f"Encoding images to latent space...")
    latent1 = encode_image(pipeline, image1)
    latent2 = encode_image(pipeline, image2)
    
    print(f"Generating morph between images:")
    print(f"  Image 1: {image1_path}")
    print(f"  Image 2: {image2_path}")
    print(f"  Frames: {n_frames + 1}")
    print(f"  Mode: {'Unstable (with diffusion)' if unstable_mode else 'Stable (direct interpolation)'}")
    
    images = []
    interp_func = slerp if interpolation == "slerp" else lerp
    
    # 准备text embeddings（如果有prompt）
    if prompt and unstable_mode:
        text_input = pipeline.tokenizer(
            prompt,
            padding="max_length",
            max_length=pipeline.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        )
        with torch.no_grad():
            text_embeddings = pipeline.text_encoder(
                text_input.input_ids.to(pipeline.device)
            )[0]
    
    for i in range(n_frames + 1):
        alpha = i / n_frames
        print(f"Generating frame {i+1}/{n_frames+1} (alpha={alpha:.2f})...")
        
        # 插值latents
        interpolated_latent = interp_func(latent1, latent2, alpha)
        
        if unstable_mode:
            # 不稳定模式：添加噪声然后通过diffusion重建
            # 这会导致细节不一致和跳跃
            print(f"  [Unstable] Adding noise and denoising...")
            
            # 添加噪声
            noise_strength = int(num_inference_steps * strength)
            pipeline.scheduler.set_timesteps(num_inference_steps)
            timesteps = pipeline.scheduler.timesteps[-noise_strength:]
            
            # 每帧使用不同的噪声
            frame_seed = seed + i * 777
            generator = torch.Generator(device="cuda").manual_seed(frame_seed)
            noise = torch.randn(
                interpolated_latent.shape,
                generator=generator,
                device=pipeline.device,
                dtype=interpolated_latent.dtype
            )
            
            # 添加噪声到latent
            noisy_latent = pipeline.scheduler.add_noise(
                interpolated_latent, noise, timesteps[0:1]
            )
            
            # 去噪过程
            latent = noisy_latent
            for t in timesteps:
                latent_model_input = pipeline.scheduler.scale_model_input(latent, t)
                
                # 使用prompt引导（如果有）
                if prompt:
                    noise_pred = pipeline.unet(
                        latent_model_input,
                        t,
                        encoder_hidden_states=text_embeddings
                    ).sample
                else:
                    # 无条件生成
                    noise_pred = pipeline.unet(
                        latent_model_input,
                        t,
                        encoder_hidden_states=None
                    ).sample
                
                latent = pipeline.scheduler.step(noise_pred, t, latent).prev_sample
            
            final_latent = latent
        else:
            # 稳定模式：直接使用插值后的latent
            final_latent = interpolated_latent
        
        # 解码latent
        with torch.no_grad():
            image = pipeline.vae.decode(
                final_latent / pipeline.vae.config.scaling_factor
            ).sample
            image = (image / 2 + 0.5).clamp(0, 1)
            image = image.cpu().permute(0, 2, 3, 1).float().numpy()[0]
            image = Image.fromarray((image * 255).astype(np.uint8))
        
        images.append(image)
        
        # 清理中间变量释放内存
        del final_latent
        if unstable_mode:
            del latent, noisy_latent, noise
        torch.cuda.empty_cache()
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    print(f"Saving GIF to {output_path}...")
    images[0].save(output_path, save_all=True, append_images=images[1:], 
                   duration=100, loop=0)
    print("Done!")
    
    # 最后清理
    del pipeline
    torch.cuda.empty_cache()
    
    return images


if __name__ == "__main__":
    # 示例: 不稳定的图像morph（没有LoRA）
    print("\n=== Unstable Image Morph (No LoRA) ===")
    morph_between_images(
         image1_path="dataset/eru/eru.jpg",
         image2_path="dataset/mio/mio.jpg",
         prompt="anime character face",
         n_frames=10,
         output_path="output/image_morph_unstable.gif",
         seed=42,
         interpolation="slerp",
         unstable_mode=True,  # 展示不稳定性：每帧添加不同噪声重建
         strength=0.5,  # 噪声强度
         num_inference_steps=30
     )
