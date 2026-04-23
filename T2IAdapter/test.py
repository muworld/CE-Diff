import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    DDIMScheduler,
)
from transformers import CLIPTokenizer, CLIPTextModel
from diffusers.models import T2IAdapter
from PIL import Image
import numpy as np
import torchvision.transforms as T
from torchvision.utils import save_image

# -----------------------------------------------
# 1. 推理配置
# -----------------------------------------------
MODEL_NAME = "runwayml/stable-diffusion-v1-5"
ADAPTER_PATH = "T2IAdapter/logs/polyp_adapter/final_step_10000"
# ADAPTER_PATH = "T2IAdapter/logs/ISIC_adapter/final_step_10000"
mask_dir = "/home/linhai/muworld/datas/polyp/TestDataset-PVT/test/masks"
# mask_dir = "/home/linhai/muworld/datas/ISIC/test/masks"
save_path = os.path.join(ADAPTER_PATH, "testset_sample")
os.makedirs(save_path, exist_ok=True)
DEVICE = "cuda"
num_inference_steps = 50
guidance_scale = 7.5
resolution = 256
batch_size = 12
PROMPT = "a photo of a polyp"
# PROMPT = "a photo of a skin lesion"
NEGATIVE_PROMPT = "low quality, blurry, artifacts, distorted"
# NEGATIVE_PROMPT = ""

# 加载模型
vae = AutoencoderKL.from_pretrained(
    MODEL_NAME, subfolder="vae", torch_dtype=torch.float32
).to(DEVICE)

unet = UNet2DConditionModel.from_pretrained(
    MODEL_NAME, subfolder="unet", torch_dtype=torch.float32
).to(DEVICE)

tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME, subfolder="tokenizer")
text_encoder = CLIPTextModel.from_pretrained(
    MODEL_NAME, subfolder="text_encoder", torch_dtype=torch.float32
).to(DEVICE)

scheduler = DDIMScheduler.from_pretrained(
    MODEL_NAME, subfolder="scheduler"
)
adapter = T2IAdapter.from_pretrained(
    ADAPTER_PATH,        
    torch_dtype=torch.float32
).to(DEVICE)

for model in [vae, unet, text_encoder, adapter]:
    model.requires_grad_(False)

vae.eval()
unet.eval()
text_encoder.eval()
adapter.eval()

# 输入的 prompt 和 negative prompt
ids = tokenizer(
    [PROMPT], 
    padding="max_length", 
    truncation=True, 
    max_length=tokenizer.model_max_length, 
    return_tensors="pt"
).input_ids.to(DEVICE)
pos_encoder_hidden_states = text_encoder(ids).last_hidden_state
neg_ids = tokenizer(
    [NEGATIVE_PROMPT], 
    padding="max_length", 
    truncation=True, 
    max_length=tokenizer.model_max_length, 
    return_tensors="pt",
).input_ids.to(DEVICE)
neg_encoder_hidden_states = text_encoder(neg_ids).last_hidden_state

# ================================
# 2. 加载 mask 和生成图像
# ================================
def load_mask(path, size=256):
    mask = Image.open(path).convert("L")
    mask = mask.resize((size, size), Image.NEAREST)
    mask = np.array(mask).astype(np.float32) / 127.5 - 1.0  # 归一化到 [-1, 1]
    mask = torch.from_numpy(mask)[None, None, ...].repeat(1, 3, 1, 1).to(DEVICE)
    return mask

# 获取文件夹中所有 mask 文件
mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])

# ================================
# 3. 对每个 mask 进行推理并保存
# ================================
from tqdm import tqdm
for i in tqdm(range(0, len(mask_files), batch_size), desc="Generating images", unit="batch"):
    batch_size = min(batch_size, len(mask_files) - i)
    mask_paths = mask_files[i:i+batch_size]
    masks = [load_mask(os.path.join(mask_dir, path)) for path in mask_paths] * 2
    masks = torch.cat(masks, dim=0)
    latents = torch.randn(batch_size, 4, resolution//8, resolution//8).to(DEVICE)

    scheduler.set_timesteps(num_inference_steps)
    for t in scheduler.timesteps:
        # 扩展 latents 以应用指导
        latent_model_input = torch.cat([latents] * 2)
        latent_model_input = scheduler.scale_model_input(latent_model_input, t)
        timesteps = torch.tensor([t]*batch_size*2, dtype=torch.long).to(DEVICE)

        neg_encoder_batch = neg_encoder_hidden_states.repeat(batch_size, 1, 1)
        pos_encoder_batch = pos_encoder_hidden_states.repeat(batch_size, 1, 1)
        encoder_hidden_states = torch.cat([neg_encoder_batch, pos_encoder_batch], dim=0)

        with torch.no_grad():
            # 预测噪声
            adapter_output = adapter(masks)
            noise_pred = unet(
                latent_model_input,
                timesteps,
                encoder_hidden_states,
                down_block_additional_residuals=adapter_output,
            ).sample

        # 对噪声进行指导
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

        # 计算下一个潜在变量
        latents = scheduler.step(noise_pred, t, latents).prev_sample

    images = vae.decode(latents / vae.config.scaling_factor).sample
    images = (images / 2 + 0.5).clamp(0, 1)

    # 保存生成的图像
    for index in range(batch_size):
        sample_name = mask_paths[index]
        save_image(images[index], os.path.join(save_path, f"{sample_name}"))

print("推理完成，图像已保存。")
