from diffusers import StableDiffusionControlNetImg2ImgPipeline, ControlNetModel
from PIL import Image
import cv2
import numpy as np
import torch

lora_path = 'ckpt/Jojo-118.safetensor'
sd_path = 'runwayml/stable-diffusion-v1-5'
controlnet_canny_path = 'lllyasviel/sd-controlnet-canny'

prompt = 'masterpiece, best quality, 1girl, Mio Akiyama, long black hair, bangs, blue eyes, shy but determined expression, black school uniform, JoJo\' Bizarre Adventure style, Araki Hirohiko, bold outlines, high-contrast shading, dynamic pose, speed lines, vibrant colors, <Jojo-118>'
neg_prompt = 'low quality, worst quality, normal quality, jpeg artifacts,extra fingers, mutated hands, poorly drawn hands, poorly drawn face, deformed, ugly,blurry, disfigured, out of focus,bad anatomy, bad proportions,text, signature, watermark, username, logo,realistic, photorealistic, 3D render, painting, oil painting, sketch,old woman, Renaissance, Leonardo da Vinci, historical'
img_path = 'inputImage/mio.jpg'
init_image = Image.open(img_path).convert("RGB")
init_image = init_image.resize((512, 666))
np_image = np.array(init_image)

# get canny image
np_image = cv2.Canny(np_image, 100, 200)
np_image = np_image[:, :, None]
np_image = np.concatenate([np_image, np_image, np_image], axis=2)
canny_image = Image.fromarray(np_image)
canny_image.save('tmp_edge.png')

controlnet = ControlNetModel.from_pretrained(controlnet_canny_path, torch_dtype=torch.float16)
pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
    sd_path, controlnet=controlnet, torch_dtype=torch.float16
)
pipe.load_lora_weights(lora_path)
pipe = pipe.to("cuda")

print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Device: {pipe.device}")

output = pipe(
    prompt=prompt,
    negative_prompt=neg_prompt,
    strength=0.8,
    guidance_scale=9.0,
    controlnet_conditioning_scale=0.7,
    num_inference_steps=50,
    image=init_image,
    cross_attention_kwargs={"scale": 1},
    control_image=canny_image,
).images[0]
output.save("tmp.png")