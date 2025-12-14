import os
import torch
from PIL import Image
import numpy as np
from pathlib import Path
import argparse
from typing import Optional, Tuple

from diffusers import (
    StableDiffusionImg2ImgPipeline,
    StableDiffusionControlNetImg2ImgPipeline,
    ControlNetModel,
    DDIMScheduler,
)
from diffusers.utils import load_image
from controlnet_aux import OpenposeDetector, CannyDetector, LineartDetector
import cv2


class ArtToAsukaTransfer:
    """艺术名画到明日香风格迁移器"""
    
    def __init__(
        self,
        base_model: str = "runwayml/stable-diffusion-v1-5",
        lora_path: str = "ckpt/Azuka.safetensor",
        use_controlnet: bool = True,
        device: str = "cuda"
    ):
        """
        初始化风格迁移器
        
        参数:
            base_model: 基础SD模型路径
            lora_path: LoRA权重路径
            use_controlnet: 是否使用ControlNet保持结构
            device: 运行设备
        """
        self.device = device
        self.use_controlnet = use_controlnet
        
        print("🔧 初始化模型...")
        
        if use_controlnet:
            # 使用ControlNet保持原画结构
            print("📐 加载 ControlNet (Canny边缘检测)...")
            controlnet = ControlNetModel.from_pretrained(
                "lllyasviel/sd-controlnet-canny",
                torch_dtype=torch.float16
            )
            
            self.pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
                base_model,
                controlnet=controlnet,
                torch_dtype=torch.float16,
                safety_checker=None
            )
        else:
            # 不使用ControlNet，纯img2img
            self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                base_model,
                torch_dtype=torch.float16,
                safety_checker=None
            )
        
        # 加载LoRA权重
        if os.path.exists(lora_path):
            print(f"🎨 加载 Asuka LoRA: {lora_path}")
            self.pipe.load_lora_weights(lora_path)
        else:
            print(f"⚠️ LoRA文件未找到: {lora_path}")
            print("   将使用基础模型（效果可能不佳）")
        
        # 使用DDIM调度器以获得更好的效果
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        
        self.pipe = self.pipe.to(device)
        self.pipe.enable_attention_slicing()
        
        # 初始化边缘检测器
        if use_controlnet:
            print("🖌️ 初始化边缘检测器...")
            self.canny_detector = CannyDetector()
        
        print("✅ 模型加载完成！")
    
    def preprocess_painting(
        self,
        image: Image.Image,
        target_size: Tuple[int, int] = (512, 512)
    ) -> Image.Image:
        """预处理输入图片"""
        # 保持宽高比，缩放到目标尺寸
        image.thumbnail(target_size, Image.Resampling.LANCZOS)
        
        # 创建目标尺寸的画布
        canvas = Image.new('RGB', target_size, (255, 255, 255))
        
        # 居中粘贴
        paste_x = (target_size[0] - image.width) // 2
        paste_y = (target_size[1] - image.height) // 2
        canvas.paste(image, (paste_x, paste_y))
        
        return canvas
    
    def extract_canny_edges(
        self,
        image: Image.Image,
        low_threshold: int = 100,
        high_threshold: int = 200
    ) -> Image.Image:
        """提取Canny边缘"""
        # 转换为numpy数组
        img_array = np.array(image)
        
        # 提取边缘
        edges = cv2.Canny(img_array, low_threshold, high_threshold)
        
        # 转回PIL Image
        edges_img = Image.fromarray(edges)
        
        return edges_img
    
    def generate_prompt(
        self,
        painting_type: str = "portrait",
        custom_prompt: Optional[str] = None
    ) -> Tuple[str, str]:
        """
        生成提示词
        
        参数:
            painting_type: 画作类型 (portrait, landscape, scene)
            custom_prompt: 自定义提示词
        
        返回:
            (正向提示词, 负向提示词)
        """
        if custom_prompt:
            positive_prompt = custom_prompt
        else:
            # 根据画作类型生成提示词
            base_prompt = "asuka langley, evangelion, anime style,anime face,Tsundere,disdain,thin,young girl"
            
            if painting_type == "portrait":
                positive_prompt = (
                    base_prompt +
                    "portrait, beautiful girl, detailed face, expressive eyes, "
                    "orange hair, red hair clips, plugsuit, "
                    "masterpiece, best quality, highly detailed, "
                    "professional digital art, vibrant colors"
                )
            elif painting_type == "landscape":
                positive_prompt = (
                    base_prompt +
                    "scenic background, asuka in landscape, "
                    "detailed environment, anime scenery, "
                    "masterpiece, best quality"
                )
            else:  # scene
                positive_prompt = (
                    base_prompt +
                    "full body, character in scene, dynamic pose, "
                    "detailed background, anime art, "
                    "masterpiece, best quality, highly detailed"
                )
        
        negative_prompt = (
            "ugly, deformed, noisy, blurry, low quality, "
            "western style, realistic, 3d, photograph, "
            "worst quality, low quality, normal quality, "
            "bad anatomy, bad hands, text, error, "
            "missing fingers, extra digit, fewer digits, "
            "watermark, signature, username"
        )
        
        return positive_prompt, negative_prompt
    
    def transfer(
        self,
        input_image: Image.Image,
        positive_prompt: str,
        negative_prompt: str,
        strength: float = 0.75,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 50,
        controlnet_conditioning_scale: float = 0.8,
        seed: Optional[int] = None
    ) -> Image.Image:
        """
        执行风格迁移
        
        参数:
            input_image: 输入的名画图片
            positive_prompt: 正向提示词
            negative_prompt: 负向提示词
            strength: 变换强度 (0-1, 越高越偏离原图)
            guidance_scale: 提示词引导强度
            num_inference_steps: 推理步数
            controlnet_conditioning_scale: ControlNet强度
            seed: 随机种子
        """
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None
        
        if self.use_controlnet:
            # 提取边缘作为控制信号
            print("🔍 提取图片结构...")
            control_image = self.extract_canny_edges(input_image)
            
            print("🎨 生成明日香风格图片...")
            result = self.pipe(
                prompt=positive_prompt,
                negative_prompt=negative_prompt,
                image=input_image,
                control_image=control_image,
                strength=strength,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                controlnet_conditioning_scale=controlnet_conditioning_scale,
                generator=generator
            ).images[0]
        else:
            # 纯img2img转换
            print("🎨 生成明日香风格图片...")
            result = self.pipe(
                prompt=positive_prompt,
                negative_prompt=negative_prompt,
                image=input_image,
                strength=strength,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                generator=generator
            ).images[0]
        
        return result
    
    def batch_transfer(
        self,
        input_dir: str,
        output_dir: str,
        painting_type: str = "portrait",
        **kwargs
    ):
        """批量处理多张名画"""
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 支持的图片格式
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        image_files = [
            f for f in input_path.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ]
        
        print(f"📁 找到 {len(image_files)} 张图片")
        print("=" * 60)
        
        positive_prompt, negative_prompt = self.generate_prompt(painting_type)
        
        for i, img_file in enumerate(image_files, 1):
            print(f"\n[{i}/{len(image_files)}] 处理: {img_file.name}")
            
            try:
                # 读取并预处理
                input_image = Image.open(img_file).convert('RGB')
                input_image = self.preprocess_painting(input_image)
                
                # 执行迁移
                result = self.transfer(
                    input_image,
                    positive_prompt,
                    negative_prompt,
                    **kwargs
                )
                
                # 保存结果
                output_file = output_path / f"asuka_{img_file.stem}.jpg"
                result.save(output_file, quality=95)
                
                print(f"✅ 保存到: {output_file}")
                
            except Exception as e:
                print(f"❌ 处理失败: {e}")
                continue
        
        print("\n" + "=" * 60)
        print(f"🎉 批处理完成！结果保存在: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='艺术名画到明日香动漫风格迁移')
    
    parser.add_argument(
        'input',
        type=str,
        help='输入图片路径或目录'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='output',
        help='输出目录 (默认: output)'
    )
    
    parser.add_argument(
        '--lora',
        type=str,
        default='ckpt/Azuka.safetensor',
        help='LoRA权重路径'
    )
    
    parser.add_argument(
        '--type',
        type=str,
        default='portrait',
        choices=['portrait', 'landscape', 'scene'],
        help='画作类型'
    )
    
    parser.add_argument(
        '--prompt',
        type=str,
        default=None,
        help='自定义正向提示词'
    )
    
    parser.add_argument(
        '--strength',
        type=float,
        default=1,
        help='转换强度 (0-1, 默认: 0.75)'
    )
    
    parser.add_argument(
        '--guidance',
        type=float,
        default=9.5,
        help='引导强度 (默认: 7.5)'
    )
    
    parser.add_argument(
        '--steps',
        type=int,
        default=50,
        help='推理步数 (默认: 50)'
    )
    
    parser.add_argument(
        '--controlnet-scale',
        type=float,
        default=0.8,
        help='ControlNet强度 (默认: 0.8)'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='随机种子'
    )
    
    parser.add_argument(
        '--no-controlnet',
        action='store_true',
        help='不使用ControlNet（可能效果较差）'
    )
    
    args = parser.parse_args()
    
    # 初始化迁移器
    transferer = ArtToAsukaTransfer(
        lora_path=args.lora,
        use_controlnet=not args.no_controlnet
    )
    
    # 生成提示词
    positive_prompt, negative_prompt = transferer.generate_prompt(
        painting_type=args.type,
        custom_prompt=args.prompt
    )
    
    print("\n" + "=" * 60)
    print("📝 提示词:")
    print(f"正向: {positive_prompt[:100]}...")
    print(f"负向: {negative_prompt[:100]}...")
    print("=" * 60 + "\n")
    
    input_path = Path(args.input)
    
    if input_path.is_file():
        # 处理单张图片
        print(f"🖼️ 处理单张图片: {input_path}")
        
        input_image = Image.open(input_path).convert('RGB')
        input_image = transferer.preprocess_painting(input_image)
        
        result = transferer.transfer(
            input_image,
            positive_prompt,
            negative_prompt,
            strength=args.strength,
            guidance_scale=args.guidance,
            num_inference_steps=args.steps,
            controlnet_conditioning_scale=args.controlnet_scale,
            seed=args.seed
        )
        
        # 保存结果
        output_path = Path(args.output)
        output_path.mkdir(parents=True, exist_ok=True)
        output_file = output_path / f"asuka_{input_path.stem}.jpg"
        result.save(output_file, quality=95)
        
        print(f"\n✅ 结果保存到: {output_file}")
        
    elif input_path.is_dir():
        # 批量处理
        transferer.batch_transfer(
            input_dir=str(input_path),
            output_dir=args.output,
            painting_type=args.type,
            strength=args.strength,
            guidance_scale=args.guidance,
            num_inference_steps=args.steps,
            controlnet_conditioning_scale=args.controlnet_scale,
            seed=args.seed
        )
    else:
        print(f"❌ 输入路径不存在: {input_path}")


if __name__ == '__main__':
    main()
