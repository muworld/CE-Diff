import os
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from cGAN import NoiseUnetGenerator
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

# ================================
# 配置
# ================================
# mask_dir = "/home/linhai/muworld/datas/polyp/TestDataset-PVT/test/masks"
mask_dir = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks"
logs = "logs/polyp/checkpoint_step_500000"
output_dir = os.path.join(logs, "trainset_samples")
checkpoint_path = os.path.join(logs, "pix2pix_netG.pth")
image_size = (256, 256)
device = "cuda:3" if torch.cuda.is_available() else "cpu"
batch_size = 12

os.makedirs(output_dir, exist_ok=True)

# ================================
# 数据集
# ================================
class MaskDataset(Dataset):
    def __init__(self, mask_dir, image_size=(384, 384)):
        self.mask_files = sorted([f for f in os.listdir(mask_dir)
                                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        self.mask_dir = mask_dir
        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.mask_files)

    def __getitem__(self, idx):
        mask_path = os.path.join(self.mask_dir, self.mask_files[idx])
        mask = Image.open(mask_path).convert("L")
        mask_tensor = self.transform(mask)
        mask_tensor = (mask_tensor > 0.5).float()  # 二值化
        return mask_tensor, self.mask_files[idx]

dataset = MaskDataset(mask_dir, image_size)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

# ================================
# 反归一化函数
# ================================
def denormalize(img_tensor):
    img_tensor = img_tensor.clamp(-1, 1)
    img_tensor = (img_tensor + 1) / 2.0
    img_tensor = img_tensor.mul(255).byte()
    return img_tensor

# ================================
# 模型加载
# ================================
netG = NoiseUnetGenerator(in_channels=1 + 1, out_channels=3, num_down=7, base_channels=64)
netG.load_state_dict(torch.load(checkpoint_path, map_location=device))
netG.to(device).eval()

# ================================
# 推理循环（batch）
# ================================
with torch.no_grad():
    for masks, filenames in tqdm(dataloader, desc="Generating"):
        masks = masks.to(device)
        fake_imgs = netG(masks)  # [B,3,H,W]
        fake_imgs = denormalize(fake_imgs.cpu())

        for i in range(fake_imgs.size(0)):
            img_pil = transforms.ToPILImage()(fake_imgs[i])
            img_pil.save(os.path.join(output_dir, filenames[i]))

print(f"生成完成，保存到 {output_dir}")
