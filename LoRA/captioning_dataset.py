# caption_dataset.py
import os
import json
from pathlib import Path
from PIL import Image
import torch
from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoTokenizer,
    AutoProcessor,
)
from qwen_vl_utils import process_vision_info  # Qwen2-VL 工具函数

# ======================
# 配置区（可按需修改）
# ======================
RAW_IMAGE_DIR = "./RawImage/Jojo-118"
OUTPUT_DIR = "./dataset"
IMAGE_SUBDIR = "Jojo-118"
MODEL_NAME = "Qwen/Qwen2-VL-2B-Instruct"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_SIZE = 512  # 目标尺寸：512×512

# 创建输出目录
output_image_dir = Path(OUTPUT_DIR) / IMAGE_SUBDIR
output_image_dir.mkdir(parents=True, exist_ok=True)
metadata_path = output_image_dir / "metadata.jsonl"

print(f"🔍 Loading model: {MODEL_NAME}")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,  # 必须！Qwen2-VL 需要 trust_remote_code
)
processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

print(f"✅ Model loaded on {DEVICE}")


def resize_and_pad(image: Image.Image, target_size: int) -> Image.Image:
    """Center crop and resize image to target_size×target_size (no white borders)"""
    w, h = image.size
    # Calculate crop size to maintain aspect ratio
    if w > h:
        new_w = int(w * target_size / h)
        new_h = target_size
    else:
        new_w = target_size
        new_h = int(h * target_size / w)
    
    # Resize first
    image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    
    # Center crop to target_size×target_size
    left = (new_w - target_size) // 2
    top = (new_h - target_size) // 2
    right = left + target_size
    bottom = top + target_size
    
    return image.crop((left, top, right, bottom))


def caption_image(image: Image.Image, model, processor) -> str:
    # 直接用 processor 处理 image + text（新版 transformers 支持）
    messages = [{
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": (
                "Describe this image in one detailed sentence for text-to-image training. "
                "Focus on style, objects, colors, and mood."
            )}
        ]
    }]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    # 关键：用 processor 直接传 image 对象（v4.46+ 支持）
    inputs = processor(
        text=[text],
        images=[image],  # ← 直接传 PIL Image
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
        )
    
    caption = processor.decode(
        generated_ids[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    ).strip()
    return caption

# ======================
# 主流程
# ======================
print(f"📂 Scanning images in: {RAW_IMAGE_DIR}")
image_files = [
    f for f in Path(RAW_IMAGE_DIR).iterdir()
    if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
]
print(f"🖼️  Found {len(image_files)} images")

metadata_lines = []

for idx, img_path in enumerate(image_files, 1):
    try:
        print(f"[{idx}/{len(image_files)}] Processing: {img_path.name}")
        
        # 1. 打开并 resize 到 512×512
        image = Image.open(img_path).convert("RGB")
        resized_image = resize_and_pad(image, TARGET_SIZE)
        
        # 2. 生成 caption
        caption = caption_image(resized_image, model, processor)
        print(f"   → Caption: {caption[:80]}...")
        
        # 3. 保存图像（JPEG, quality=95）
        output_img_path = output_image_dir / img_path.with_suffix(".jpg").name
        resized_image.save(output_img_path, "JPEG", quality=95)
        
        # 4. 收集 metadata
        metadata_lines.append({
            "file_name": output_img_path.name,
            "text": caption
        })

    except Exception as e:
        print(f"   ❌ Error on {img_path.name}: {e}")
        continue

# 写入 metadata.jsonl
print(f"💾 Writing metadata to: {metadata_path}")
with open(metadata_path, "w", encoding="utf-8") as f:
    for item in metadata_lines:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("🎉 Done!")
print(f"📁 Output:")
print(f"   Images: {output_image_dir}")
print(f"   Metadata: {metadata_path}")