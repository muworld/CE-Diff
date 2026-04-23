import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
from diffusers import StableDiffusionBrushNetPipeline, UniPCMultistepScheduler
import torch
import cv2, os
import numpy as np
from PIL import Image, ImageOps
from transformers import AutoTokenizer, PretrainedConfig
from diffusers.models.unets.unet_2d_condition_2 import CrossAttention
from models.unet_2d_condition import UNet2DConditionModelCustom
from models.brushnet import BrushNetModelCustom
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPTextModel
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
)
from torchvision import transforms
import torch.nn.functional as F


class TestDataset(Dataset):
    def __init__(self, mask_dir, image_dir, encoder_hidden_states, image_size=384):
        masks_list = [
            os.path.join(mask_dir, x)
            for x in os.listdir(mask_dir)
            if x.endswith("png") or x.endswith("jpg")
        ]
        masks_list.sort()
        self.masks_list = masks_list
        
        image_list = [
            os.path.join(image_dir, x)
            for x in os.listdir(image_dir)
            if x.endswith("png") or x.endswith("jpg")
        ]
        image_list.sort()
        self.image_list = image_list
        self.encoder_hidden_states = encoder_hidden_states
        self.image_size = image_size

        # 定义 transforms_mask      
        self.transform_mask = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(), 
        ])
        # transforms_image
        self.transform_image = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(), 
        ])

    def __len__(self):
        return len(self.masks_list)

    def __getitem__(self, idx):
        mask_path = self.masks_list[idx]
        image_path = self.image_list[idx]
        save_name = Path(mask_path).stem

        mask = Image.open(mask_path).convert("L")  # 单通道
        image = Image.open(image_path)
        mask_tensor = self.transform_mask(mask) 
        image_tensor = self.transform_image(image)

        return mask_tensor, image_tensor, self.encoder_hidden_states, save_name


if __name__ == "__main__":

    root = "brushnet/logs/Polyp_brushnet_attn_contra_neg_masked_edge/checkpoint-130000"
    # mask_dir = "/home/linhai/muworld/GAN/datas/polyp_processed/test/masks"
    mask_dir = "/home/linhai/muworld/GAN/datas/polyp_processed/masks"
    image_dir = "/home/linhai/muworld/GAN/datas/polyp_processed/images"
    # mask_dir = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks"
    base_model_path = "/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/"
    caption = "a photo of a polyp" # "a photo of a breast lesion"
    save_dir_name = "loss_results" # "inference_results"
    batch_size = 4
    num_inference_steps = 100 
    image_size = 384
    brushnet_path = os.path.join(root, "brushnet")
    unet_path = os.path.join(root, "unet")
    torch_dtype = torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    save_root = os.path.join(root, save_dir_name)
    os.makedirs(save_root, exist_ok=True)
    
    brushnet = BrushNetModelCustom.from_pretrained(brushnet_path).to(device)
    unet = UNet2DConditionModelCustom.from_pretrained(unet_path).to(device)
    text_encoder = CLIPTextModel.from_pretrained(base_model_path, subfolder="text_encoder").to(device)
    vae = AutoencoderKL.from_pretrained(base_model_path, subfolder="vae").to(device)
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        subfolder="tokenizer",
        use_fast=False,
    )
    
    brushnet.eval()
    unet.eval()
    text_encoder.eval()
    vae.eval()

    inputs = tokenizer(
        caption, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
    )
    input_ids = inputs.input_ids.to(device)
    encoder_hidden_states = text_encoder(input_ids, return_dict=False)[0][0]
    # print("encoder_hidden_states shape:", encoder_hidden_states.shape)
    scheduler = DDIMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=False
    )
    generator = torch.Generator(device=device).manual_seed(998244353)
    dataset = TestDataset(
        mask_dir, 
        image_dir,
        encoder_hidden_states=encoder_hidden_states,
        image_size=image_size,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    from tqdm import tqdm
    with torch.inference_mode():
        for batch in tqdm(dataloader):
            mask_tensor, image_tensor, encoder_hidden_states_batch, save_names = batch
            mask_tensor = mask_tensor.to(device)
            image_tensor = (image_tensor * 2.0 - 1).to(device)
            encoder_hidden_states_batch = encoder_hidden_states_batch.to(device)
            # print("encoder_hidden_states_batch shape:", encoder_hidden_states_batch.shape)

            batch_size = mask_tensor.shape[0]
            latent_h = latent_w = image_size // 8
            
            mask_tensor = torch.nn.functional.interpolate(
                mask_tensor, 
                size=(latent_h, latent_w),
                mode="nearest",
            )
            conditioning_latents = mask_tensor
            image_tensor = vae.encode(image_tensor).latent_dist.sample()
            image_tensor = image_tensor * 0.18215
            
            loss_list = []
            t_list = []

            # 4️⃣ DDIM 推理循环
            scheduler.set_timesteps(num_inference_steps)
            for t in scheduler.timesteps:
                noise = torch.randn(
                    batch_size, unet.config.in_channels, latent_h, latent_w,
                    device=device, generator=generator, dtype=torch_dtype
                )
                timesteps = torch.full((batch_size,), t, dtype=torch.long, device=device)
                latents = scheduler.add_noise(image_tensor, noise, timesteps)
                # forward BrushNet
                brushnet_output, mid_residual_feature = brushnet(
                    latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states_batch,
                    brushnet_cond=conditioning_latents,
                    return_dict=True,
                )
                up_block_res_samples = brushnet_output.up_block_res_samples
                down_block_res_samples = brushnet_output.down_block_res_samples
                mid_block_res_sample = brushnet_output.mid_block_res_sample

                # ② forward UNet
                model_pred = unet(
                    latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states_batch,
                    down_block_add_samples=[
                        sample.to(dtype=torch_dtype) for sample in down_block_res_samples
                    ],
                    mid_block_add_sample=mid_block_res_sample.to(dtype=torch_dtype),
                    up_block_add_samples=[
                        sample.to(dtype=torch_dtype) for sample in up_block_res_samples
                    ],
                    return_dict=False,
                )[0]
                
                loss = F.mse_loss(noise, model_pred)
                
                loss_list.append(loss.item())
                t_list.append(t)
                
            import matplotlib.pyplot as plt
            plt.figure(figsize=(8,5))
            plt.plot(t_list, loss_list, marker='o')
            plt.xlabel('timestep')
            plt.ylabel('MSE Loss')
            plt.title('Loss vs DDIM Timestep')
            plt.grid(True)
            plt.savefig(os.path.join(save_root, "loss_vs_timestep.png"), dpi=300, bbox_inches='tight')

            #     # ③ DDIM step 更新 latent
            #     latents = scheduler.step(model_pred, t, latents).prev_sample

            # # 5️⃣ 解码 VAE
            # images = vae.decode(latents / 0.18215).sample  # scale factor 根据训练 VAE
            # images = (images.clamp(-1, 1) + 1) / 2  # [0,1]
            # images = images.cpu().permute(0, 2, 3, 1).numpy()  # NHWC

            # # 6️⃣ 保存图片
            # for img_array, name in zip(images, save_names):
            #     save_path = os.path.join(save_root , f"{name}.png")
            #     Image.fromarray((img_array * 255).astype("uint8")).save(save_path)
        
