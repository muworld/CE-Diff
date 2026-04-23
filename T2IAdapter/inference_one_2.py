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

# -----------------------------------------------
# 1. 推理配置
# -----------------------------------------------
# MODEL_NAME = "/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/"
MODEL_NAME = "runwayml/stable-diffusion-v1-5"
ADAPTER_PATH = "T2IAdapter/logs/polyp_adapter/final_step_10000"
# file_name = [
#     "ISIC_0000000",
#     "ISIC_0000009",
#     "ISIC_0000034",
#     "ISIC_0000085",
#     "ISIC_0000091",
#     "ISIC_0000104",
#     "ISIC_0000154",
#     "ISIC_0000171"
# ]
# file_name = [
#     "",
#     "15",
#     "125",
#     "356",
#     "415",
#     "578",
#     "581",
#     "cju2qqn5ys4uo0988ewrt2ip2",
#     "cju2ricdv2iys0878sv1adh0u",
#     "cju2sszfq3uye0878sucelzk2",
#     "cju2ysg748ru80878sp6j0gm0"
# ]
DEVICE = "cuda"
num_inference_steps = 50
guidance_scale = 7.5
resolution = 256
batch_size = 10
num_batches = 1
PROMPT = "a photo of a polyp"
# PROMPT = "a photo of a skin lesion"
# NEGATIVE_PROMPT = "low quality, blurry, artifacts, distorted"
NEGATIVE_PROMPT = None

# mask_path = "/home/linhai/muworld/datas/ISIC/train/masks/ISIC_0000065.png"
# mask_path = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks/38.png"
# mask_path = "/home/linhai/muworld/datas/polyp/TestDataset-PVT/test/masks/11CVC-ColonDB.png"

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

ids = tokenizer(
    [PROMPT]*batch_size, 
    padding="max_length", 
    truncation=True, 
    max_length=tokenizer.model_max_length, 
    return_tensors="pt"
).input_ids.to(DEVICE)
pos_encoder_hidden_states = text_encoder(ids).last_hidden_state
if NEGATIVE_PROMPT is not None:
    neg_ids = tokenizer(
        [NEGATIVE_PROMPT]*batch_size, 
        padding="max_length", 
        truncation=True, 
        max_length=tokenizer.model_max_length, 
        return_tensors="pt",
    ).input_ids.to(DEVICE)
    neg_encoder_hidden_states = text_encoder(neg_ids).last_hidden_state
    encoder_hidden_states = torch.cat([neg_encoder_hidden_states, pos_encoder_hidden_states], dim=0)
else:
    encoder_hidden_states = pos_encoder_hidden_states

def load_mask(path, size=256):
    mask = Image.open(path).convert("L")
    mask = mask.resize((size, size), Image.NEAREST)
    mask = np.array(mask).astype(np.float32) / 127.5 - 1.0  # 归一化到 [-1, 1]
    mask = torch.from_numpy(mask)[None, None, ...].repeat(1, 3, 1, 1).to(DEVICE)
    return mask

for _ in range(8):
    save_path = f"T2IAdapter/logs/polyp_adapter/final_step_10000/save_two/{_ + 1}"
    os.makedirs(save_path, exist_ok=True)
    mask = load_mask(f"./T2IAdapter/logs/polyp_adapter/final_step_10000/sample_mask/mask/{_ + 1}.png")

    for b in range(num_batches):

        latents = torch.randn(batch_size, 4, resolution//8, resolution//8).to(DEVICE)

        scheduler.set_timesteps(num_inference_steps)
        for t in scheduler.timesteps:
            # 扩展 latents 以应用指导
            latent_model_input = torch.cat([latents] * 2) if NEGATIVE_PROMPT is not None else latents
            latent_model_input = scheduler.scale_model_input(latent_model_input, t)
            timesteps = torch.tensor([t]*batch_size*2, dtype=torch.long) if NEGATIVE_PROMPT is not None else torch.tensor([t]*batch_size, dtype=torch.long)
            timesteps = timesteps.to(DEVICE)

            with torch.no_grad():
                # 预测噪声
                adapter_output = adapter(mask)
                noise_pred = unet(
                    latent_model_input,
                    timesteps,
                    encoder_hidden_states,
                    down_block_additional_residuals=adapter_output,
                ).sample

            if NEGATIVE_PROMPT is not None:
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            # 计算下一个潜在变量
            latents = scheduler.step(noise_pred, t, latents).prev_sample

        images = vae.decode(latents / vae.config.scaling_factor).sample
        images = (images / 2 + 0.5).clamp(0, 1)
        from torchvision.utils import save_image
        for i in range(images.shape[0]):
            save_image(images[i], os.path.join(save_path, f"{b*batch_size+i}.png"))

