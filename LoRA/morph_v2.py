import torch
import os
from inversion_pipeline import InversionPipeline

lora_path = 'ckpt/eru.safetensor'
lora_path2 = 'ckpt/mio.safetensor'
sd_path = 'runwayml/stable-diffusion-v1-5'
output_dir = 'output_keyframes'


@torch.no_grad()
def slerp(p0, p1, fract_mixing: float):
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


# 创建输出目录
os.makedirs(output_dir, exist_ok=True)

# 加载模型
pipeline: InversionPipeline = InversionPipeline.from_pretrained(
    sd_path).to("cuda")
pipeline.load_lora_weights(lora_path, adapter_name='a')
pipeline.load_lora_weights(lora_path2, adapter_name='b')

# 图像路径和 prompt
img1_path = 'dataset/eru/eru.jpg'
img2_path = 'dataset/mio/mio.jpg'
prompt = 'anime character face'

# DDIM Inversion
print("Running DDIM inversion...")
latent1 = pipeline.inverse(img1_path, prompt, 40, guidance_scale=1)
latent2 = pipeline.inverse(img2_path, prompt, 40, guidance_scale=1)

# 生成 8 张关键帧（包括头尾）
n_keyframes = 8
print(f"Generating {n_keyframes} keyframes...")

for i in range(n_keyframes):
    # 计算插值比例：0, 1/7, 2/7, ..., 6/7, 1
    alpha = i / (n_keyframes - 1)
    
    # 设置 LoRA 权重
    pipeline.set_adapters(["a", "b"], adapter_weights=[1 - alpha, alpha])
    
    # 插值 latent
    latent = slerp(latent1, latent2, alpha)
    
    # 生成图像
    output = pipeline(prompt=prompt, latents=latent,
                      guidance_scale=1.0).images[0]
    
    # 保存为 JPG
    output_path = os.path.join(output_dir, f'keyframe_{i:02d}_alpha_{alpha:.3f}.jpg')
    output.save(output_path, quality=95)
    print(f"Saved: {output_path}")

print(f"\nAll keyframes saved to '{output_dir}/' directory")
