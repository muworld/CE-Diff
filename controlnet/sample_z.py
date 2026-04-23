# -*- coding: utf-8 -*-
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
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

from datasets.mask_controlnet import MaskControlNetDataset

def str2list(s: str):
    # 逗号分隔的目录列表；允许只有一个目录
    return [x.strip() for x in s.split(",") if x.strip()]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained_model", type=str, default="/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/")
    p.add_argument("--resolution", type=int, default=384)
    p.add_argument("--train_batch_size", type=int, default=1)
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
    args.mask_dir = ["/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks/",]
    args.image_dir = ["/home/linhai/muworld/datas/polyp/TrainDataset-PVT/images/",]
    args.control_path = os.path.join(root, "final")
    save_root = os.path.join(root, "SD_process_result")
    os.makedirs(save_root, exist_ok=True)
    num_inference_steps = 50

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
    noise_scheduler = DDIMScheduler(
        beta_start=0.00085, 
        beta_end=0.012, 
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=False
    )

    # 4) 构建统一 input_ids（所有样本相同）
    input_ids = tokenizer(
        args.prompt,
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    ).input_ids[0]  # shape: (seq_len,)

    dataset = MaskControlNetDataset(
        image_dirs=args.image_dir,
        mask_dirs=args.mask_dir,
        input_ids=input_ids,
        size=args.resolution
    )
    train_dataloader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True, num_workers=4, pin_memory=True)

    # 8) 训练循环
    controlnet.eval(); unet.eval(); vae.eval(); text_encoder.eval()

    from tqdm import tqdm
    with torch.inference_mode():
        batch = next(iter(train_dataloader))
        input_ids_b = batch["input_ids"].to(device)
        encoder_hidden_states = text_encoder(input_ids_b)[0].to(device)
        images = batch["pixel_values"].to(device)
        save_image(
            images[0],
            os.path.join(save_root, "0.png"),
            normalize=True,
            value_range=(-1, 1),
        )
        latents = vae.encode(images).latent_dist.sample() * 0.18215
        bsz = args.train_batch_size
        control = batch["control"].to(device, dtype=torch.float32)
        noise_scheduler.set_timesteps(num_inference_steps)
        t_list = []
        image_list = []
        for noise_t in range(0,1000,20):
            noise_timesteps = torch.full((bsz,), noise_t, device=device).long()
            noisy_latents = noise_scheduler.add_noise(latents, torch.randn_like(latents), noise_timesteps)
            for t in range(noise_t, -1, -20):
                timesteps = torch.full((bsz,), t, device=device).long()
                # ControlNet 残差
                down_samples, mid_sample = controlnet(
                    sample=noisy_latents,
                    timestep=timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    controlnet_cond=control,
                    return_dict=False,
                )
                # UNet 预测噪声
                noise_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    # down_block_additional_residuals=down_samples,
                    # mid_block_additional_residual=mid_sample,
                ).sample
                step_result = noise_scheduler.step(
                    model_output=noise_pred,
                    timestep=t,
                    sample=noisy_latents
                )

                noisy_latents = step_result.prev_sample
            images = vae.decode(noisy_latents / 0.18215).sample
            t_list.append(noise_t)
            image_list.append(images.cpu())
    for t, imgs in zip(t_list, image_list):
        # imgs: (1, 3, H, W)
        img = imgs[0]
        filename = f"{t}.png"
        path = os.path.join(save_root, filename)

        save_image(
            img,
            path,
            normalize=True,
            value_range=(-1, 1),
        )


if __name__ == "__main__":
    main()
