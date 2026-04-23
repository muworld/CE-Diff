# -*- coding: utf-8 -*-
import os
from typing import List, Dict, Any
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import numpy as np
import torch.nn.functional as F

class MaskControlNetDataset(Dataset):
    """
    给定两个文件夹列表：
      image_dirs: [dir1, dir2, ...]  每个文件夹中是图片
      mask_dirs:  [dir1, dir2, ...]  每个文件夹中是mask（与图片文件名对应）
    要求两者长度一致且文件顺序一一对应。
    所有样本共用同一 input_ids。
    """

    def __init__(
        self,
        image_dirs: List[str],
        mask_dirs: List[str],
        input_ids: torch.LongTensor,
        size: int = 384,
    ):
        assert len(image_dirs) == len(mask_dirs), "image_dirs 与 mask_dirs 长度必须一致"
        self.image_dirs = image_dirs
        self.mask_dirs = mask_dirs
        self.input_ids = input_ids  # shape: (seq_len,)
        self.size = size

        # 定义图像与 mask 的变换
        self.image_transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

        # 生成文件路径对列表
        self.pairs = []
        for img_dir, m_dir in zip(image_dirs, mask_dirs):
            imgs = sorted([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
            masks = sorted([f for f in os.listdir(m_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
            assert len(imgs) == len(masks), f"目录不匹配: {img_dir}, {m_dir}"
            for img_name, mask_name in zip(imgs, masks):
                self.pairs.append((os.path.join(img_dir, img_name),
                                   os.path.join(m_dir, mask_name)))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, mask_path = self.pairs[idx]
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)
        if mask.mode != "RGB":
            mask = mask.convert("L")

        image = self.image_transform(image)  # [-1,1]
        mask_tensor = self.mask_transform(mask)  # [0,1]
        if mask_tensor.shape[0] == 1:
            mask_tensor = mask_tensor.repeat(3, 1, 1)
        control = (mask_tensor - 0.5) / 0.5  # [-1,1]

        return {
            "pixel_values": image,
            "control": control,
            "input_ids": self.input_ids,  # 所有样本共享
            "image_name": os.path.basename(img_path),
        }
        
        
class ACDCDataset(MaskControlNetDataset):
    def __init__(
        self,
        image_dirs: List[str],
        mask_dirs: List[str],
        input_ids: torch.LongTensor,
        size: int = 384,
        num_classes: int = 4,
    ):
        super().__init__(image_dirs, mask_dirs, input_ids, size)
        self.num_classes = num_classes
        self.size = size

    def __getitem__(self, idx: int):
        img_path, mask_path = self.pairs[idx]
        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path)
        if mask.mode != "RGB":
            mask = mask.convert("L")

        image = self.image_transform(image)

        mask = mask.resize((self.size, self.size), resample=Image.NEAREST)
        mask = torch.from_numpy(np.array(mask))[None, ...]
        if mask.shape[0] == 1:
            mask = mask.repeat(3, 1, 1)
        return {
            "pixel_values": image,
            "control": mask,
            "input_ids": self.input_ids,  # 所有样本共享
            "image_name": os.path.basename(img_path),
        }
    
if __name__ == "__main__":
    # 简单测试
    image_dirs = ["/home/linhai/muworld/datas/ACDC/train/images/"]
    mask_dirs  = ["/home/linhai/muworld/datas/ACDC/train/masks/"]
    dummy_input_ids = torch.randint(0, 1000, (77,))

    dataset = ACDCDataset(
        image_dirs=image_dirs,
        mask_dirs=mask_dirs,
        input_ids=dummy_input_ids,
        size=384,
    )

    print(f"数据集大小: {len(dataset)}")
    sample = dataset[0]
    print(f"pixel_values shape: {sample['pixel_values'].shape}", 
          f"min: {sample['pixel_values'].min()}, max: {sample['pixel_values'].max()}")
    print(f"control shape: {sample['control'].shape}", 
          f"min: {sample['control'].min()}, max: {sample['control'].max()}")
    print(f"input_ids shape: {sample['input_ids'].shape}")