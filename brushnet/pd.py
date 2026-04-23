import os
import torch
import lpips
import numpy as np
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from itertools import combinations


def load_images(folder, image_size=256):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # [-1,1]
    ])

    images = []
    for fname in sorted(os.listdir(folder)):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            img = Image.open(os.path.join(folder, fname)).convert('RGB')
            images.append(transform(img))
    return images


def compute_pd_lpips(image_folder, device='cuda'):
    # LPIPS model
    loss_fn = lpips.LPIPS(net='alex').to(device)
    loss_fn.eval()

    images = load_images(image_folder)
    images = torch.stack(images).to(device)

    lpips_values = []

    with torch.no_grad():
        for i, j in tqdm(list(combinations(range(len(images)), 2)),
                         desc="Computing LPIPS"):
            d = loss_fn(images[i:i+1], images[j:j+1])
            lpips_values.append(d.item())

    lpips_values = np.array(lpips_values)

    pd_mean = lpips_values.mean()
    pd_std = lpips_values.std()   

    return pd_mean, pd_std


if __name__ == "__main__":
    image_folder = "brushnet/logs/Polyp_brushnet_attn_contra_neg_masked_edge_1-24/checkpoint-100000/11CVC-ColonDB"
    device = "cuda:2" if torch.cuda.is_available() else "cpu"

    mean_lpips, std_lpips = compute_pd_lpips(image_folder, device)

    print(f"Intra-LPIPS: {mean_lpips:.4f} ± {std_lpips:.4f}")
