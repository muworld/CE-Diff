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
    def __init__(self, masks_list, prompt_states, neg_prompt_states, image_size=384):
        self.masks_list = masks_list
        self.image_size = image_size
        self.prompt_states = prompt_states
        self.neg_prompt_states = neg_prompt_states

        # 定义 transforms
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=Image.NEAREST),
            transforms.ToTensor(), 
        ])

    def __len__(self):
        return len(self.masks_list)

    def __getitem__(self, idx):
        mask_path = self.masks_list[idx]

        mask = Image.open(mask_path).convert("L")  # 单通道
        mask_tensor = self.transform(mask) 

        return mask_tensor, self.prompt_states, self.neg_prompt_states, idx

if __name__ == "__main__":

    root = "brushnet/logs/Polyp_brushnet_attn_contra_neg_masked_edge_1-24/checkpoint-190000"
    # root = "brushnet/logs/Polyp_brushnet_attn_contra_neg_masked_edge_3/checkpoint-150000"
    # mask_path = "/home/linhai/muworld/datas/polyp/TestDataset-PVT/test/masks/11CVC-ColonDB.png"
    mask_path = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks/51.png"
    # mask_path = "/home/linhai/muworld/datas/ISIC/train/masks/ISIC_0000009.png"
    save_dir_name = "sample_51" # "inference_results"
    masks_list = [mask_path] * 30
    base_model_path = "/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/"
    prompt = "a photo of a polyp" # "a photo of a breast lesion"
    # prompt = "a photo of a skin lesion"
    neg_prompt = "low quality, blurry, artifacts"
    batch_size = 1
    num_inference_steps = 50 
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
        prompt, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
    )
    input_ids = inputs.input_ids.to(device)
    prompt_states = text_encoder(input_ids, return_dict=False)[0][0]
    inputs = tokenizer(
        neg_prompt, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
    )
    input_ids = inputs.input_ids.to(device)
    neg_prompt_states = text_encoder(input_ids, return_dict=False)[0][0]

    scheduler = DDIMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=False
    )
    generator = torch.Generator(device=device).manual_seed(998244353)
    dataset = TestDataset(
        masks_list, 
        prompt_states,
        neg_prompt_states,
        image_size=image_size,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size)
    from tqdm import tqdm
    with torch.inference_mode():
        for batch in tqdm(dataloader):
            mask_tensor, prompt_states, neg_prompt_states, save_names = batch
            # mask_tensor = mask_tensor.to(device)
            batch_size = mask_tensor.shape[0]
            mask_tensor = torch.cat([mask_tensor,mask_tensor]).to(device)
            encoder_hidden_states = torch.cat([neg_prompt_states, prompt_states]).to(device)
            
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
                put_latents = torch.cat([latents, latents]).to(device)
                timesteps = torch.full((batch_size*2,), t, dtype=torch.long, device=device)
                # ① forward BrushNet
                b0=put_latents.shape[0]
                if not (
                    timesteps.shape[0] == b0 and
                    encoder_hidden_states.shape[0] == b0 and
                    conditioning_latents.shape[0] == b0
                ):
                    print(put_latents.shape, timesteps.shape, encoder_hidden_states.shape, conditioning_latents.shape)
                brushnet_output, mid_residual_feature = brushnet(
                    put_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    brushnet_cond=conditioning_latents,
                    return_dict=True,
                )
                up_block_res_samples = brushnet_output.up_block_res_samples
                down_block_res_samples = brushnet_output.down_block_res_samples
                mid_block_res_sample = brushnet_output.mid_block_res_sample

                # ② forward UNet
                model_pred = unet(
                    put_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_add_samples=[
                        sample.to(dtype=torch_dtype) for sample in down_block_res_samples
                    ],
                    mid_block_add_sample=mid_block_res_sample.to(dtype=torch_dtype),
                    up_block_add_samples=[
                        sample.to(dtype=torch_dtype) for sample in up_block_res_samples
                    ],
                    return_dict=False,
                )[0]

                uncond = model_pred[:batch_size]
                cond = model_pred[batch_size:]
                pred = uncond + 7.5 * (cond - uncond)

                # ③ DDIM step 更新 latent
                latents = scheduler.step(pred, t, latents).prev_sample

            # 5️⃣ 解码 VAE
            images = vae.decode(latents / 0.18215).sample  # scale factor 根据训练 VAE
            images = (images.clamp(-1, 1) + 1) / 2  # [0,1]
            images = images.cpu().permute(0, 2, 3, 1).numpy()  # NHWC

            # 6️⃣ 保存图片
            for img_array, name in zip(images, save_names):
                save_path = os.path.join(save_root , f"{name}.png")
                Image.fromarray((img_array * 255).astype("uint8")).save(save_path)
        
