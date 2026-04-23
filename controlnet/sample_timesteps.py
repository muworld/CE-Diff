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
    sample_name = "139.png"
    mask_path = f"/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks/{sample_name}"
    image_path = f"/home/linhai/muworld/datas/polyp/TrainDataset-PVT/images/{sample_name}"
    args.control_path = os.path.join(root, "final")
    save_root = os.path.join(root, "control_process_result_2")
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
    noise_scheduler.set_timesteps(num_inference_steps)
    controlnet.eval(); unet.eval(); vae.eval(); text_encoder.eval()
    bsz = args.train_batch_size

    # 4) 构建统一 input_ids（所有样本相同）
    input_ids = tokenizer(
        args.prompt,
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    ).input_ids.to(device)  # shape: (seq_len,)
    with torch.no_grad():
        encoder_hidden_states = text_encoder(input_ids)[0]
    encoder_hidden_states = encoder_hidden_states.repeat(bsz, 1, 1)

    @torch.inference_mode()
    def generate_images(latents, control, current_step):
        noise_timesteps = torch.full((bsz,), current_step, device=device).long()
        noisy_latents = noise_scheduler.add_noise(latents, torch.randn_like(latents), noise_timesteps)
        for t in range(current_step, -1, -20):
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
                down_block_additional_residuals=down_samples,
                mid_block_additional_residual=mid_sample,
            ).sample
            step_result = noise_scheduler.step(
                model_output=noise_pred,
                timestep=t,
                sample=noisy_latents
            )

            noisy_latents = step_result.prev_sample
        images = vae.decode(noisy_latents / 0.18215).sample
        return images

    # 读取原始图像
    import PIL.Image as Image
    img = Image.open(image_path).convert("RGB")
    img = img.resize((args.resolution, args.resolution))
    mask = Image.open(mask_path).convert("L")
    mask = mask.resize((args.resolution, args.resolution))
    import torchvision.transforms as T
    transform = T.ToTensor()
    origin = transform(img).unsqueeze(0).to(device) * 2 - 1  # [-1, 1]
    control = transform(mask).unsqueeze(0).to(device)  # [0, 1]
    control = (control - 0.5) / 0.5  # [-1, 1]
    control = control.repeat(1, 3, 1, 1)
    latents = vae.encode(origin).latent_dist.sample() * 0.18215

    for t in range(0,1000,20):
        imgs = generate_images(latents, control, t)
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
