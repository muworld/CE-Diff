import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
from diffusers import StableDiffusionBrushNetPipeline, UniPCMultistepScheduler
import torch
import os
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


class TestDataset(Dataset):
    def __init__(self, mask_dir, encoder_hidden_states, image_size=384):
        masks_list = [
            os.path.join(mask_dir, x)
            for x in os.listdir(mask_dir)
            if x.endswith("png") or x.endswith("jpg")
        ]
        masks_list.sort()
        self.masks_list = masks_list
        self.encoder_hidden_states = encoder_hidden_states
        self.image_size = image_size

        # 定义 transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=Image.NEAREST),
            transforms.ToTensor(), 
        ])

    def __len__(self):
        return len(self.masks_list)

    def __getitem__(self, idx):
        mask_path = self.masks_list[idx]
        save_name = Path(mask_path).stem

        mask = Image.open(mask_path).convert("L")  # 单通道
        mask_tensor = self.transform(mask) 

        return mask_tensor, self.encoder_hidden_states, save_name

if __name__ == "__main__":

    root = "brushnet/logs/Polyp_brushnet_attn_contra_neg_masked_edge_3/checkpoint-150000"
    mask_dir = "/home/linhai/muworld/datas/polyp/TestDataset-PVT/test/masks"
    # mask_dir = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks"
    base_model_path = "/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/"
    caption = "a photo of a polyp" # "a photo of a breast lesion"
    neg_prompt = "low quality, blurry, artifacts"
    save_dir_name = "testset_sample" # "inference_results"
    batch_size = 2
    num_inference_steps = 50 
    guidance_scale = 7.5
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
    neg_inputs = tokenizer(
        neg_prompt, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
    )
    neg_input_ids = neg_inputs.input_ids.to(device)
    neg_encoder_hidden_states = text_encoder(neg_input_ids, return_dict=False)[0]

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
        encoder_hidden_states=encoder_hidden_states,
        image_size=image_size,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    from tqdm import tqdm
    with torch.inference_mode():
        for batch in tqdm(dataloader):
            mask_tensor, encoder_hidden_states_batch, save_names = batch
            batch_size = mask_tensor.shape[0]
            mask_tensor = mask_tensor.to(device)
            encoder_hidden_states_brushnet = encoder_hidden_states_batch.to(device)
            if guidance_scale > 1.0:
                # 复制负面 prompt 的 hidden states
                neg_encoder_hidden_states_batch = neg_encoder_hidden_states.repeat(batch_size, 1, 1)
                # 拼接正负面 hidden states
                encoder_hidden_states_unet = torch.cat(
                    [neg_encoder_hidden_states_batch, encoder_hidden_states_batch], dim=0
                ).to(device)
            else:
                encoder_hidden_states_unet = encoder_hidden_states_batch.to(device)
            # print("encoder_hidden_states_batch shape:", encoder_hidden_states_batch.shape)
            
            latent_h = latent_w = image_size // 8
            latents = torch.randn(
                batch_size, unet.config.in_channels, latent_h, latent_w,
                device=device, generator=generator, dtype=torch_dtype
            )
            
            mask_tensor = torch.nn.functional.interpolate(
                mask_tensor, 
                size=(latent_h, latent_w),
                mode="nearest",
            )
            conditioning_latents = mask_tensor

            # 4️⃣ DDIM 推理循环
            scheduler.set_timesteps(num_inference_steps)
            for t in scheduler.timesteps:
                timesteps = torch.full((batch_size,), t, dtype=torch.long, device=device)
                # ① forward BrushNet
                brushnet_output, mid_residual_feature = brushnet(
                    latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states_brushnet,
                    brushnet_cond=conditioning_latents,
                    return_dict=True,
                )
                up_block_res_samples = brushnet_output.up_block_res_samples
                down_block_res_samples = brushnet_output.down_block_res_samples
                mid_block_res_sample = brushnet_output.mid_block_res_sample

                if guidance_scale > 1.0:
                    latent_model_input = torch.cat([latents, latents], dim=0)
                    timesteps_input = torch.cat([timesteps, timesteps], dim=0)

                    down_block_res_samples = [
                        torch.cat([sample, sample], dim=0) for sample in down_block_res_samples
                    ]

                    mid_block_res_sample = torch.cat([mid_block_res_sample,
                                                    mid_block_res_sample], dim=0)

                    up_block_res_samples = [
                        torch.cat([sample, sample], dim=0) for sample in up_block_res_samples
                    ]

                else:
                    latent_model_input = latents
                    timesteps_input = timesteps
                # ② forward UNet
                model_pred = unet(
                    latent_model_input,
                    timesteps_input,
                    encoder_hidden_states=encoder_hidden_states_unet,
                    down_block_add_samples=[
                        sample.to(dtype=torch_dtype) for sample in down_block_res_samples
                    ],
                    mid_block_add_sample=mid_block_res_sample.to(dtype=torch_dtype),
                    up_block_add_samples=[
                        sample.to(dtype=torch_dtype) for sample in up_block_res_samples
                    ],
                    return_dict=False,
                )[0]
                
                if guidance_scale > 1.0:
                    noise_uncond, noise_text = model_pred.chunk(2)
                    model_pred = noise_uncond + guidance_scale * (noise_text - noise_uncond)

                # ③ DDIM step 更新 latent
                latents = scheduler.step(model_pred, t, latents).prev_sample

            # 5️⃣ 解码 VAE
            images = vae.decode(latents / 0.18215).sample  # scale factor 根据训练 VAE
            images = (images.clamp(-1, 1) + 1) / 2  # [0,1]
            images = images.cpu().permute(0, 2, 3, 1).numpy()  # NHWC

            # 6️⃣ 保存图片
            for img_array, name in zip(images, save_names):
                save_path = os.path.join(save_root , f"{name}.png")
                Image.fromarray((img_array * 255).astype("uint8")).save(save_path)
        
