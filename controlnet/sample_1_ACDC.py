# -*- coding: utf-8 -*-
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse
from typing import List, Tuple
from PIL import Image
import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UNet2DConditionModel
import numpy as np

ALLOWED_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

def load_mask_as_control(path: str, size: int = 384) -> Image.Image:
    img = Image.open(path).convert("L")
    img = img.resize((size, size), Image.NEAREST)
    img = torch.from_numpy(np.array(img)).unsqueeze(0).float()
    img = img.repeat(3, 1, 1)
    return img

def list_masks(masks_dir: str) -> List[Tuple[str, str]]:
    files = []
    for name in sorted(os.listdir(masks_dir)):
        if name.lower().endswith(ALLOWED_EXTS):
            files.append((os.path.join(masks_dir, name), os.path.splitext(name)[0]))
    if not files:
        raise FileNotFoundError(f"No mask images found in: {masks_dir}")
    return files

def parse_args():
    p = argparse.ArgumentParser(description="Batch sample all masks in a folder with ControlNet")
    p.add_argument("--base_model", type=str, default="/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/")
    p.add_argument("--train_unet_decoder", type=bool, default=True, help="Unfreeze UNet decoder (up_blocks) for finetune")
    p.add_argument("--negative_prompt", type=str, default="low quality, blurry, artifacts")
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--num_inference_steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=7.5)
    p.add_argument("--conditioning_scale", type=float, default=1.0, help="controlnet_conditioning_scale")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32", "bf16"])
    p.add_argument("--batch_size", type=int, default=8, help="How many masks per diffusion call")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--cpu_offload", action="store_true", help="Enable CPU offload to save VRAM")
    return p.parse_args()

def main():
    args = parse_args()
    root = "./controlnet/logs/ACDC-controlnet"
    args.control_path = os.path.join(root, "final")
    args.out_dir = os.path.join(args.control_path, "samples_0x1_4")
    args.mask_out_dir = os.path.join(args.out_dir, "masks")  # New folder for masks
    args.image_out_dir = os.path.join(args.out_dir, "images")  # New folder for generated images
    args.prompt = "a photo of a short-axis cardiac MRI slice"
    mask_path = "/home/linhai/muworld/datas/ACDC/masks/patient005_frame02_slice_10.png"
    # Create necessary output directories
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.mask_out_dir, exist_ok=True)
    os.makedirs(args.image_out_dir, exist_ok=True)

    # dtype
    torch_dtype = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]

    # load models
    controlnet = ControlNetModel.from_pretrained(args.control_path, torch_dtype=torch_dtype)
    if args.train_unet_decoder:
        unet_path = os.path.join(args.control_path, "unet")
        unet = UNet2DConditionModel.from_pretrained(unet_path, torch_dtype=torch_dtype)
    else:
        unet = UNet2DConditionModel.from_pretrained(args.base_model, torch_dtype=torch_dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        args.base_model,
        unet=unet,
        controlnet=controlnet,
        torch_dtype=torch_dtype,
        safety_checker=None,
    )
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(args.device)

    masks_list = [mask_path] * 30

    # prepare generator(s)
    # 为了稳定复现：对每个样本用 (seed + idx)
    base_gen = torch.Generator(device=args.device if not args.cpu_offload else ("cuda" if torch.cuda.is_available() else "cpu"))
    base_gen = base_gen.manual_seed(args.seed)

    def generator_for(indices: List[int]):
        # 为每个样本派生一个 generator，保证不同样本不同 seed
        gens = []
        for i in indices:
            g = torch.Generator(device=base_gen.device)
            g.manual_seed(args.seed + i)
            gens.append(g)
        return gens if len(gens) > 1 else gens[0]

    # batching
    bs = max(1, args.batch_size)
    total = len(masks_list)
    print(f"Found {total} mask(s). Sampling with batch_size={bs} ...")

    for start in range(0, total, bs):
        batch = masks_list[start:start+bs]
        batch_imgs = [load_mask_as_control(p, size=args.height) for p in batch]
        batch_prompts = [args.prompt] * len(batch)
        batch_neg = [args.negative_prompt] * len(batch)
        gens = generator_for(list(range(start, start + len(batch))))

        result = pipe(
            prompt=batch_prompts if len(batch) > 1 else args.prompt,
            negative_prompt=batch_neg if len(batch) > 1 else args.negative_prompt,
            image=batch_imgs if len(batch) > 1 else batch_imgs[0],
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            controlnet_conditioning_scale=args.conditioning_scale,
            height=args.height,
            width=args.width,
            generator=gens,
        )

        for idx, img in enumerate(result.images):
            image_out_path = os.path.join(args.image_out_dir, f"{start*bs + idx}.png")
            img.save(image_out_path)

            mask_resized = batch_imgs[idx][0].cpu().numpy()
            mask_resized = Image.fromarray(mask_resized.astype(np.uint8))
            if mask_resized.size != (args.width, args.height):
                mask_resized = mask_resized.resize((args.width, args.height), Image.NEAREST)
            mask_out_path = os.path.join(args.mask_out_dir, f"{start*bs + idx}.png")
            mask_resized.save(mask_out_path)        

    print("All done.")

if __name__ == "__main__":
    main()
