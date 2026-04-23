import os
import glob
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

class PolypDataset(Dataset):
    def __init__(self, image_dirs, mask_dirs, transform=None, binarization=False):
        """
        Args:
            image_dirs (List[str]): 
            mask_dirs (List[str]): 
            transform (callable, optional): 
        """
        assert len(image_dirs) == len(mask_dirs), "图像和mask路径数量必须一致"
        self.image_paths = []
        self.mask_paths = []
        self.transform = transform
        self.binarization = binarization

        for img_dir, mask_dir in zip(image_dirs, mask_dirs):
            images = sorted(glob.glob(os.path.join(img_dir, '*')))
            masks = sorted(glob.glob(os.path.join(mask_dir, '*')))
            assert len(images) == len(masks), f"{img_dir} 和 {mask_dir} 中的图像数量不匹配"
            self.image_paths.extend(images)
            self.mask_paths.extend(masks)
        # print(len(self.image_paths), len(self.mask_paths),"###################")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L")

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        if self.binarization:
            mask = (mask > 0.5).float()

        return image, mask
    
class ACDCDataset(Dataset):
    def __init__(self, image_dirs, mask_dirs, img_transform=None, mask_transform=None):
        assert len(image_dirs) == len(mask_dirs), "图像和mask路径数量必须一致"
        self.image_paths = []
        self.mask_paths = []
        self.img_transform = img_transform
        self.mask_transform = mask_transform

        for img_dir, mask_dir in zip(image_dirs, mask_dirs):
            images = sorted(glob.glob(os.path.join(img_dir, '*')))
            masks = sorted(glob.glob(os.path.join(mask_dir, '*')))
            assert len(images) == len(masks), f"{img_dir} 和 {mask_dir} 中的图像数量不匹配"
            self.image_paths.extend(images)
            self.mask_paths.extend(masks)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx]).convert("L")
        if self.img_transform:
            image = self.img_transform(image)
        if self.mask_transform:
            mask  = self.mask_transform(mask)

        return image, mask
    
if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize((384,384)),
        transforms.ToTensor(),
    ])
    db_train_subset = PolypDataset(
        ["/home/linhai/muworld/datas/polyp/TrainDataset-PVT/images/",
        ], 
        ["/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks/",
        ], 
        transform=transform
    )
    from torchvision.utils import save_image
    dataloader = DataLoader(db_train_subset)
    for i, (image, mask) in enumerate(dataloader):
        print(image.shape, mask.shape)
        if i > 3:
            break

