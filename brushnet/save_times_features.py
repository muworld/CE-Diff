import numpy as np
from PIL import Image
from diffusers import DDIMScheduler, AutoencoderKL
import os
from models.brushnet import BrushNetModelCustom
from transformers import CLIPTextModel, AutoTokenizer
import random
import torch

if __name__ == "__main__":

    image_path = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/images/" 
    mask_path = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks/"
    base_model_path = "/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/"
    brushnet_root = "brushnet/logs/Polyp_brushnet_attn_contra_neg_masked_edge/checkpoint-130000/brushnet"
    caption = "a photo of a polyp" 
    # class_num = 1000
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # name_list = os.listdir(image_path)
    name_list = ["466.png"]

    scheluder = DDIMScheduler()
    brushnet = BrushNetModelCustom.from_pretrained(brushnet_root).to(device)
    vae = AutoencoderKL.from_pretrained(base_model_path, subfolder="vae").to(device)
    text_encoder = CLIPTextModel.from_pretrained(base_model_path, subfolder="text_encoder").to(device)

    brushnet.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    brushnet.eval()
    vae.eval()
    text_encoder.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        subfolder="tokenizer",
        use_fast=False,
    )

    inputs = tokenizer(
        caption, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
    )
    input_ids = inputs.input_ids.to(device)
    encoder_hidden_states = text_encoder(input_ids, return_dict=False)[0]

    features = []
    labels = []

    for _, name in enumerate(name_list):
        print(_)
        img = Image.open(os.path.join(image_path, name)).convert("RGB")
        img = img.resize((384, 384), Image.BICUBIC)
        img_np = (np.array(img) / 255.0 * 2 - 1).astype(np.float32)
        img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
        mask = Image.open(os.path.join(mask_path, name)).convert("L")
        mask = mask.resize((384//8, 384//8), Image.NEAREST)
        mask_np = (np.array(mask) / 255.0).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            latents = vae.encode(img_tensor.to(device)).latent_dist.sample() * vae.config.scaling_factor
            for t in range(1000):
                timesteps = torch.tensor([t], dtype=torch.long).to(device)
                noisy = scheluder.add_noise(latents.to(device), torch.randn_like(latents).to(device), timesteps)
                conditioning_latents = mask_tensor.to(device)
                brushnet_output, mid_residual_feature = brushnet(
                    noisy,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    brushnet_cond=conditioning_latents,
                    return_dict=True,
                )
                features.append(brushnet_output.mid_block_res_sample)
                labels.append(t)

    features = torch.cat(features, dim=0)
    features_np = features.cpu().numpy()
    labels_np = np.array(labels)
    np.save("brushnet/tsne/tsne_data/ours_times_features.npy", features_np)
    np.save("brushnet/tsne/tsne_data/ours_times_labels.npy", labels_np)