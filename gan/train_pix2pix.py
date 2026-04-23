import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from PIL import Image
import os
from models.architectures.pix2pix.generator_discriminator import PatchDiscriminator
from cGAN import NoiseUnetGenerator
from torchvision.transforms import InterpolationMode

# ================================
# 1. 定义 GAN 损失（BCE）
# ================================
def gan_loss(pred, target_is_real):
    target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
    return nn.functional.binary_cross_entropy_with_logits(pred, target)

# ================================
# 2. 示例 Dataset：mask→image
# ================================
class MaskImageDataset(Dataset):
    def __init__(self, image_dir, mask_dir, image_size=(384, 384), threshold=0.5):
        """
        Args:
            mask_dir (str): mask 图像所在目录
            image_dir (str): 原图所在目录
            image_size (tuple): resize 大小，如 (256, 256)
            threshold (float): mask 二值化阈值
        """
        self.mask_dir = mask_dir
        self.image_dir = image_dir
        self.image_size = image_size
        self.threshold = threshold

        self.mask_files = sorted([
            f for f in os.listdir(mask_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])

        self.image_files = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])

        assert len(self.mask_files) == len(self.image_files), \
            "mask 与 image 数量不一致！"

        self.transform_mask = transforms.Compose([
            transforms.Resize(image_size, interpolation=InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])
        self.transform_image = transforms.Compose([
            transforms.Resize(image_size, interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                 std=[0.5, 0.5, 0.5])
        ])

    def __len__(self):
        return len(self.mask_files)

    def __getitem__(self, idx):
        mask_path = os.path.join(self.mask_dir, self.mask_files[idx])
        image_path = os.path.join(self.image_dir, self.image_files[idx])

        # load image & mask
        mask = Image.open(mask_path).convert("L")
        image = Image.open(image_path).convert("RGB")

        # apply transforms
        mask = self.transform_mask(mask)
        image = self.transform_image(image)

        # 二值化 mask：大于阈值变 1，其他为 0
        mask = (mask > self.threshold).float()

        return mask, image


# ================================
# 3. 训练代码
# ================================
def train_pix2pix(image_dir, mask_dir, logs, total_steps=20000, save_interval=10000,
                  device="cuda", batch_size=4, num_workers=4):
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    netG = NoiseUnetGenerator(in_channels=1 + 1, out_channels=3, num_down=7, base_channels=64).to(device)
    netD = PatchDiscriminator(in_channels=1 + 3).to(device)
    netG.init_weights()
    netD.init_weights()
    
    opt_G = optim.Adam(netG.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_D = optim.Adam(netD.parameters(), lr=2e-4, betas=(0.5, 0.999))

    dataset = MaskImageDataset(image_dir, mask_dir, image_size=(256, 256))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=True)

    l1_loss = nn.L1Loss()

    netG.train()
    netD.train()
    from tqdm import tqdm
    step = 0
    loop = tqdm(total=total_steps, desc="Training Steps")
    while step < total_steps:
        for mask, real_img in dataloader:
            if step >= total_steps:
                break

            mask = mask.to(device, non_blocking=True)
            real_img = real_img.to(device, non_blocking=True)

            # ---------------------
            # Train Discriminator
            # ---------------------
            opt_D.zero_grad()
            fake_for_d = netG(mask).detach()
            real_pair = torch.cat([mask, real_img], dim=1)
            fake_pair = torch.cat([mask, fake_for_d], dim=1)

            pred_real = netD(real_pair)
            pred_fake = netD(fake_pair)

            loss_d_real = gan_loss(pred_real, True)
            loss_d_fake = gan_loss(pred_fake, False)
            loss_D = 0.5 * (loss_d_real + loss_d_fake)
            loss_D.backward()
            opt_D.step()

            # ---------------------
            # Train Generator
            # ---------------------
            opt_G.zero_grad()
            fake_img = netG(mask)
            fake_pair_for_g = torch.cat([mask, fake_img], dim=1)
            pred_fake_for_G = netD(fake_pair_for_g)

            loss_g_gan = gan_loss(pred_fake_for_G, True)
            loss_g_l1 = l1_loss(fake_img, real_img) * 100.0
            loss_G = loss_g_gan + loss_g_l1
            loss_G.backward()
            opt_G.step()

            # 更新 tqdm
            loop.set_postfix(D=f"{loss_D.item():.4f}", G=f"{loss_G.item():.4f}")
            loop.update(1)
            step += 1

            # ---------------------
            # 每 save_interval 步保存一次
            # ---------------------
            if step % save_interval == 0:
                save_dir = os.path.join(logs, f"checkpoint_step_{step}")
                os.makedirs(save_dir, exist_ok=True)
                torch.save(netG.state_dict(), os.path.join(save_dir, f"pix2pix_netG.pth"))
                torch.save(netD.state_dict(), os.path.join(save_dir, f"pix2pix_netD.pth"))
                print(f"\nSaved checkpoint at step {step} -> {save_dir}\n")

    loop.close()

    # 最后再保存一次
    torch.save(netG.state_dict(), os.path.join(logs, "pix2pix_netG.pth"))
    torch.save(netD.state_dict(), os.path.join(logs, "pix2pix_netD.pth"))




if __name__ == "__main__":
    image_dir = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/images"
    mask_dir = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks"
    logs = "logs/polyp"
    os.makedirs(logs, exist_ok=True)
    total_steps = 500000
    save_interval = 10000
    device = "cuda:1" if torch.cuda.is_available() else "cpu"
    batch_size = 6
    os.makedirs(logs, exist_ok=True)
    train_pix2pix(image_dir=image_dir, mask_dir=mask_dir, 
                  total_steps=total_steps, save_interval=save_interval,
                  logs=logs, device=device, batch_size=batch_size)
