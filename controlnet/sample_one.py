# -*- coding: utf-8 -*-
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import os, argparse, torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from accelerate import Accelerator
from accelerate.utils import set_seed
from transformers import CLIPTokenizer, CLIPTextModel
from diffusers import AutoencoderKL, UNet2DConditionModel, DDIMScheduler, ControlNetModel
from torch.optim import AdamW
from torchvision.utils import save_image
from PIL import Image
import numpy as np
import torchvision.transforms as T
import cv2

from datasets.mask_controlnet import MaskControlNetDataset

def str2list(s: str):
    # 逗号分隔的目录列表；允许只有一个目录
    return [x.strip() for x in s.split(",") if x.strip()]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained_model", type=str, default="/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/")
    p.add_argument("--resolution", type=int, default=384)
    p.add_argument("--train_batch_size", type=int, default=2)
    p.add_argument("--max_train_steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mixed_precision", type=str, default="fp16", choices=["no","fp16","bf16"])
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--checkpointing_steps", type=int, default=2000)
    p.add_argument("--resume_from", type=str, default="None")
    p.add_argument("--prompt", type=str, default="a photo of a polyp") 
    return p.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = "./controlnet/logs/polyp-controlnet"
    sample_name = "139.png"
    mask_path = f"/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks/{sample_name}"
    args.control_path = os.path.join(root, "final")
    save_root = os.path.join(root, "control_one_1")
    prompt = "a photo of a polyp, yellow"
    neg_prompt = "low quality, blurry, artifacts, distorted"
    neg_prompt = ""
    os.makedirs(save_root, exist_ok=True)
    num_inference_steps = 50
    guidance_scale = 7.5

    # 1) 加载基础模型（冻结）
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model, subfolder="text_encoder").to(device)
    vae = AutoencoderKL.from_pretrained(args.pretrained_model, subfolder="vae").to(device)
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model, subfolder="unet").to(device)
    controlnet = ControlNetModel.from_pretrained(args.control_path).to(device)
    controlnet.enable_gradient_checkpointing()
    for m in (vae, text_encoder, unet, controlnet):
        m.requires_grad_(False)

    # 3) 调度器
    noise_scheduler = DDIMScheduler.from_pretrained(args.pretrained_model, subfolder="scheduler")
    noise_scheduler.set_timesteps(num_inference_steps)
    controlnet.eval(); unet.eval(); vae.eval(); text_encoder.eval()
    bsz = args.train_batch_size

    # 4) 构建统一 input_ids（所有样本相同）
    input_ids = tokenizer(
        [prompt]*bsz,
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    ).input_ids.to(device)  # shape: (seq_len,)
    neg_input_ids = tokenizer(
        [neg_prompt]*bsz,
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    ).input_ids.to(device)        
    with torch.no_grad():
        pos_hidden_states = text_encoder(input_ids)[0]
        neg_hidden_states = text_encoder(neg_input_ids)[0]
    encoder_hidden_states = torch.cat([neg_hidden_states, pos_hidden_states], dim=0)

    for xx in range(10):
        # 读取原始图像
        mask = Image.open(mask_path).convert("L")
        mask = mask.resize((args.resolution, args.resolution))
        # mask_np = np.array(mask, dtype=np.uint8)
        # kernel = np.ones((40,40), np.uint8)
        # dilated_np = cv2.dilate(mask_np, kernel, iterations=2) 
        # kernel = np.ones((40,40), np.uint8)
        # eroded_np = cv2.erode(dilated_np, kernel, iterations=2) 
        # mask = Image.fromarray(np.uint8(eroded_np))      
        transform = T.ToTensor()
        control = transform(mask).unsqueeze(0).to(device)  # [0, 1]
        control = (control - 0.5) / 0.5  # [-1, 1]
        control = control.repeat(bsz * 2, 3, 1, 1)

        latents = torch.randn((bsz, 4, args.resolution // 8, args.resolution // 8), device=device)
        for t in noise_scheduler.timesteps:
            timesteps = torch.full((bsz*2,), t, device=device).long()
            latents_input = torch.cat([latents]*2, dim=0)
            with torch.no_grad():
                # ControlNet 残差
                down_samples, mid_sample = controlnet(
                    sample=latents_input,
                    timestep=timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=control,
                    return_dict=False,
                )
                # UNet 预测噪声
                noise_pred = unet(
                    latents_input,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_additional_residuals=down_samples,
                    mid_block_additional_residual=mid_sample,
                ).sample
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
            latents = noise_scheduler.step(
                model_output=noise_pred,
                timestep=t,
                sample=latents
            ).prev_sample

        images = vae.decode(latents / 0.18215).sample
        imgs = (images.clamp(-1, 1) + 1) / 2.0  # [-1,1] -> [0,1]
        for i in range(bsz):
            save_image(imgs[i], os.path.join(save_root, f"{xx}_{i}.png"))
    print("Sampling completed.")

if __name__ == "__main__":
    main()
