#!/usr/bin/env python3
"""
图片预处理脚本 - 为LoRA训练准备数据集
将图片统一处理为512x512的.jpg格式，保持宽高比
"""

import os
from PIL import Image
from pathlib import Path
import argparse
from tqdm import tqdm


def process_image(image_path, output_path, target_size=(512, 512), quality=95):
    """
    处理单张图片：缩放并居中到目标尺寸
    
    参数:
        image_path: 输入图片路径
        output_path: 输出图片路径
        target_size: 目标尺寸 (宽, 高)
        quality: JPEG质量 (1-100)
    """
    try:
        # 打开图片
        img = Image.open(image_path)
        
        # 转换为RGB模式（处理RGBA、灰度图等）
        if img.mode != 'RGB':
            # 如果是RGBA，先创建黑色背景
            if img.mode == 'RGBA':
                background = Image.new('RGB', img.size, (0, 0, 0))
                background.paste(img, mask=img.split()[3])  # 使用alpha通道作为mask
                img = background
            else:
                img = img.convert('RGB')
        
        # 计算缩放比例，保持宽高比
        img.thumbnail(target_size, Image.Resampling.LANCZOS)
        
        # 创建黑色背景的目标尺寸图片
        new_img = Image.new('RGB', target_size, (0, 0, 0))
        
        # 计算居中位置
        paste_x = (target_size[0] - img.width) // 2
        paste_y = (target_size[1] - img.height) // 2
        
        # 将缩放后的图片居中粘贴
        new_img.paste(img, (paste_x, paste_y))
        
        # 保存为JPEG
        new_img.save(output_path, 'JPEG', quality=quality, optimize=True)
        
        return True
        
    except Exception as e:
        print(f"❌ 处理失败 {image_path.name}: {str(e)}")
        return False


def batch_process_images(
    input_dir,
    output_dir=None,
    target_size=(512, 512),
    quality=95,
    overwrite=False
):
    """
    批量处理图片
    
    参数:
        input_dir: 输入目录
        output_dir: 输出目录（None则覆盖原目录）
        target_size: 目标尺寸
        quality: JPEG质量
        overwrite: 是否覆盖已存在的文件
    """
    
    input_path = Path(input_dir)
    
    if not input_path.exists():
        print(f"❌ 输入目录不存在: {input_dir}")
        return
    
    # 如果没有指定输出目录，创建一个processed子目录
    if output_dir is None:
        output_path = input_path / "processed"
    else:
        output_path = Path(output_dir)
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff', '.tif'}
    
    # 获取所有图片文件
    image_files = [
        f for f in input_path.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    ]
    
    if not image_files:
        print(f"❌ 在 {input_dir} 中没有找到图片文件")
        return
    
    print("=" * 60)
    print("🎨 图片预处理 - LoRA训练数据集准备")
    print("=" * 60)
    print(f"📁 输入目录: {input_path}")
    print(f"📁 输出目录: {output_path}")
    print(f"📊 找到图片: {len(image_files)} 张")
    print(f"📐 目标尺寸: {target_size[0]}x{target_size[1]}")
    print(f"🎯 JPEG质量: {quality}")
    print("=" * 60)
    print()
    
    success_count = 0
    skip_count = 0
    fail_count = 0
    
    # 处理每张图片
    for img_file in tqdm(image_files, desc="处理中"):
        # 生成输出文件名（统一为.jpg）
        output_filename = img_file.stem + '.jpg'
        output_file = output_path / output_filename
        
        # 检查是否已存在
        if output_file.exists() and not overwrite:
            skip_count += 1
            continue
        
        # 处理图片
        if process_image(img_file, output_file, target_size, quality):
            success_count += 1
        else:
            fail_count += 1
    
    print()
    print("=" * 60)
    print("✅ 处理完成！")
    print(f"📊 统计:")
    print(f"   ✓ 成功: {success_count} 张")
    print(f"   ⊘ 跳过: {skip_count} 张")
    print(f"   ✗ 失败: {fail_count} 张")
    print(f"📁 输出位置: {output_path.absolute()}")
    print("=" * 60)
    print()
    print("💡 下一步: 使用这些图片训练LoRA模型")


def main():
    parser = argparse.ArgumentParser(description='批量处理图片为LoRA训练准备数据集')
    
    parser.add_argument(
        'input_dir',
        type=str,
        help='输入图片目录'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='输出目录（默认: input_dir/processed）'
    )
    
    parser.add_argument(
        '--size',
        type=int,
        default=512,
        help='目标尺寸（正方形，默认: 512）'
    )
    
    parser.add_argument(
        '--quality',
        type=int,
        default=95,
        help='JPEG质量 1-100（默认: 95）'
    )
    
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='覆盖已存在的文件'
    )
    
    args = parser.parse_args()
    
    batch_process_images(
        input_dir=args.input_dir,
        output_dir=args.output,
        target_size=(args.size, args.size),
        quality=args.quality,
        overwrite=args.overwrite
    )


if __name__ == '__main__':
    main()
