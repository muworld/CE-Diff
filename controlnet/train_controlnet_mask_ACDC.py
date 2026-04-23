# -*- coding: utf-8 -*-
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import os, argparse, torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from accelerate import Accelerator
from accelerate.utils import set_seed
from transformers import CLIPTokenizer, CLIPTextModel
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler, ControlNetModel
from torch.optim import AdamW

from datasets.mask_controlnet import ACDCDataset

def str2list(s: str):
    # 逗号分隔的目录列表；允许只有一个目录
    return [x.strip() for x in s.split(",") if x.strip()]

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained_model", type=str, default="/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/")
    p.add_argument("--output_dir", type=str, default="./control_net/logs/ACDC-controlnet_unet")
    p.add_argument("--train_unet_decoder", type=bool, default=True, help="Unfreeze UNet decoder (up_blocks) for finetune")
    p.add_argument("--lr_unet_decoder", type=float, default=1e-4, help="LR for UNet decoder")
    p.add_argument("--num_classes", type=int, default=4) 
    p.add_argument("--resolution", type=int, default=384)
    p.add_argument("--train_batch_size", type=int, default=12)
    p.add_argument("--max_train_steps", type=int, default=600000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mixed_precision", type=str, default="fp16", choices=["no","fp16","bf16"])
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--checkpointing_steps", type=int, default=20000)
    p.add_argument("--resume_from", type=str, default=None)
    p.add_argument("--prompt", type=str, default="a photo of a short-axis cardiac MRI slice") 
    return p.parse_args()

def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    accelerator = Accelerator(
        mixed_precision=None if args.mixed_precision == "no" else args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        project_dir=args.output_dir
    )

    # 1) 加载基础模型（冻结）
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.pretrained_model, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(args.pretrained_model, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model, subfolder="unet")
    for m in (vae, text_encoder, unet):
        m.requires_grad_(False)

    # 2) 解冻 UNet 的 decoder（上采样端）+ 输出层
    if args.train_unet_decoder:
        unet.enable_gradient_checkpointing()
        for name, p in unet.named_parameters():
            if name.startswith("up_blocks") or name.startswith("conv_norm_out") or name.startswith("conv_out"):
                p.requires_grad_(True)

    # 2) 仅训练 ControlNet
    # controlnet = ControlNetModel.from_unet(unet, conditioning_channels=args.num_classes)
    controlnet = ControlNetModel.from_unet(unet)
    controlnet.enable_gradient_checkpointing()
    for p in controlnet.parameters():
        p.requires_grad_(True)

    # 3) 调度器
    noise_scheduler = DDPMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear")

    # 4) 构建统一 input_ids（所有样本相同）
    input_ids = tokenizer(
        args.prompt,
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    ).input_ids[0]  # shape: (seq_len,)

    # 5) 数据集与加载器（用你的 dataset）
    # image_dirs = ["/home/linhai/muworld/datas/polyp/TrainDataset-PVT/images/"]
    # mask_dirs  = ["/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks/"]
    image_dirs = ["/home/linhai/muworld/datas/ACDC/train/images/"]
    mask_dirs  = ["/home/linhai/muworld/datas/ACDC/train/masks/"]
    dataset = ACDCDataset(
        image_dirs=image_dirs,
        mask_dirs=mask_dirs,
        input_ids=input_ids,
        size=args.resolution,
    )
    train_dataloader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True, num_workers=4, pin_memory=True)

    # 6) 优化器
    cn_params = [p for p in controlnet.parameters() if p.requires_grad]
    ud_params = [p for n, p in unet.named_parameters() if p.requires_grad]

    param_groups = [{"params": cn_params, "lr": args.lr, "weight_decay": 1e-2}]
    if args.train_unet_decoder and len(ud_params):
        param_groups.append({"params": ud_params, "lr": args.lr_unet_decoder, "weight_decay": 1e-2})

    optimizer = AdamW(param_groups, betas=(0.9, 0.999))
    
    # 7) Accelerate 准备
    controlnet, optimizer, train_dataloader, text_encoder, vae, unet = accelerator.prepare(
        controlnet, optimizer, train_dataloader, text_encoder, vae, unet
    )

    # 8) 训练循环
    controlnet.train()
    vae.eval(); text_encoder.eval()
    unet.train() if args.train_unet_decoder else unet.eval()
    global_step = 0
    progress_bar = tqdm(total=args.max_train_steps, disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Training ControlNet (mask)")

    while global_step < args.max_train_steps:
        for batch in train_dataloader:
            with accelerator.accumulate(controlnet):
                # 文本编码（整个 batch 同一个 input_ids）
                input_ids_b = batch["input_ids"].to(accelerator.device)
                encoder_hidden_states = text_encoder(input_ids_b)[0]

                # VAE -> latents
                pixel_values = batch["pixel_values"].to(accelerator.device, dtype=vae.dtype)
                latents = vae.encode(pixel_values).latent_dist.sample() * 0.18215

                # 添加噪声
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # Control 条件（mask）
                control = batch["control"].to(accelerator.device, dtype=latents.dtype)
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

                loss = torch.nn.functional.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
                accelerator.backward(loss)

                optimizer.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)
                progress_bar.set_postfix(loss=f"{loss.item():.4f}")

                if args.checkpointing_steps and (global_step % args.checkpointing_steps == 0):
                    if accelerator.is_main_process:
                        save_dir = os.path.join(args.output_dir, f"step-{global_step}")
                        accelerator.print(f"Saving to {save_dir}")
                        accelerator.wait_for_everyone()
                        # —— 关键修改：兼容单/多卡保存 ——
                        # ControlNet
                        unwrapped_cn = accelerator.unwrap_model(controlnet)
                        state_cn = accelerator.get_state_dict(controlnet)
                        unwrapped_cn.save_pretrained(save_dir, state_dict=state_cn, safe_serialization=True)

                        # UNet（只有在训练 decoder 时才保存一份新的）
                        if args.train_unet_decoder:
                            unwrapped_unet = accelerator.unwrap_model(unet)
                            state_unet = accelerator.get_state_dict(unet)
                            unwrapped_unet.save_pretrained(os.path.join(save_dir, "unet"), state_dict=state_unet, safe_serialization=True)

            if global_step >= args.max_train_steps:
                break

    if accelerator.is_main_process:
        final_dir = os.path.join(args.output_dir, "final")
        accelerator.print(f"Saving to {final_dir}")
        accelerator.wait_for_everyone()
        # —— 关键修改：最终保存同理 ——
        # ControlNet
        unwrapped_cn = accelerator.unwrap_model(controlnet)
        state_cn = accelerator.get_state_dict(controlnet)
        unwrapped_cn.save_pretrained(final_dir, state_dict=state_cn, safe_serialization=True)

        # UNet（只有在训练 decoder 时才保存一份新的）
        if args.train_unet_decoder:
            unwrapped_unet = accelerator.unwrap_model(unet)
            state_unet = accelerator.get_state_dict(unet)
            unwrapped_unet.save_pretrained(os.path.join(final_dir, "unet"), state_dict=state_unet, safe_serialization=True)

if __name__ == "__main__":
    main()
