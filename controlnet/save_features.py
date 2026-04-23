import numpy as np
from PIL import Image
from diffusers import DDIMScheduler, AutoencoderKL, ControlNetModel
import os
from transformers import CLIPTextModel, AutoTokenizer
import random
import torch

if __name__ == "__main__":

    image_path = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/images/" 
    mask_path = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks/"
    base_model_path = "/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/"
    caption = "a photo of a polyp" 
    # class_num = 1000
    device = "cuda:1" if torch.cuda.is_available() else "cpu"
    name_list = os.listdir(image_path)

    scheluder = DDIMScheduler()
    controlnet = ControlNetModel.from_pretrained("controlnet/logs/polyp-controlnet/final").to(device)
    vae = AutoencoderKL.from_pretrained(base_model_path, subfolder="vae").to(device)
    text_encoder = CLIPTextModel.from_pretrained(base_model_path, subfolder="text_encoder").to(device)
    controlnet.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    controlnet.eval()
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
        mask = mask.resize((384, 384), Image.NEAREST)
        mask_np = (np.array(mask) / 127.5 - 1).astype(np.float32)
        mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0)
        mask_tensor = mask_tensor.repeat(1, 3, 1, 1)

        with torch.no_grad():
            latents = vae.encode(img_tensor.to(device)).latent_dist.sample() * vae.config.scaling_factor
            timesteps = torch.tensor([1], dtype=torch.long).to(device)
            noisy = scheluder.add_noise(latents.to(device), torch.randn_like(latents).to(device), timesteps)
            down_samples, mid_sample = controlnet(
                sample=noisy,
                timestep=timesteps,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_cond=mask_tensor.to(device),
                return_dict=False,
            )
            # print(mid_sample)
            features.append(mid_sample)
            labels.append(_)

    features = torch.cat(features, dim=0)
    features_np = features.cpu().numpy()
    labels_np = np.array(labels)
    np.save("brushnet/tsne/tsne_data/controlnet_features.npy", features_np)