import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# print(f"kill -9 {os.getpid()}", flush=True)
import torch
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.tensorboard import SummaryWriter  
from dataset.polyp import ACDCDataset
from models.unet import UNet
import torchvision.transforms as transforms
from tqdm import tqdm
from dataset.sampler import BalancedBatchSampler
from models.attenunet import get_attenunet_model
from monai.losses import DiceCELoss
import torch.nn.functional as F
from PIL import Image
import numpy as np
from torchvision.transforms import InterpolationMode

img_transform = transforms.Compose([
    transforms.Resize((384, 384), interpolation=InterpolationMode.BILINEAR),
    transforms.ToTensor(),  # 图像变成 float [0,1]
])

def mask_transform(mask: Image.Image):
    mask = mask.resize((384, 384), resample=Image.NEAREST)
    mask = np.array(mask, dtype=np.uint8)       # 仍是整数类别
    mask = torch.from_numpy(mask).long().unsqueeze(0)  # (1,H,W)
    return mask


@torch.no_grad()
def validate(
    model,
    loader,
    device,
    num_classes: int = 4,          # 多类：>=2；二分类：=1
    threshold: float = 0.5,        # 仅用于二分类
    ignore_index: int | None = 0,  # 多类时是否忽略某个类（默认忽略背景0）；不忽略可设为 None
    eps: float = 1e-6,
):
    """
    计算数据集平均 Dice / IoU。
    - 多类：pred = argmax(logits) 得到离散标签，再 one-hot 后按类求分，再取均值（可忽略背景）
    - 二类：sigmoid + 阈值化，计算二分类 Dice/IoU

    期望 DataLoader 产出:
      images: (B, C, H, W)
      masks : (B, 1, H, W) 或 (B, H, W)，多类标签为 {0..num_classes-1}
    """
    model.eval()
    dice_sum, iou_sum, n_samples = 0.0, 0.0, 0

    is_multiclass = num_classes > 1
    model_device = next(model.parameters()).device
    if device is None:
        device = model_device

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        # 统一 masks 形状为 (B, 1, H, W)
        masks = masks.to(device, non_blocking=True)
        if masks.ndim == 3:
            masks = masks.unsqueeze(1)

        logits = model(images)

        if is_multiclass:
            # logits: (B, C, H, W)  -> preds: (B, 1, H, W)
            preds = torch.argmax(logits, dim=1, keepdim=True)  # 离散标签 0..C-1

            # one-hot: (B, 1, H, W) -> (B, C, H, W)
            t = F.one_hot(masks.squeeze(1).long(), num_classes=num_classes).permute(0, 3, 1, 2).float()
            p = F.one_hot(preds.squeeze(1).long(), num_classes=num_classes).permute(0, 3, 1, 2).float()

            # 按类统计
            dims = (0, 2, 3)
            inter = (t * p).sum(dim=dims)
            denom_dice = t.sum(dim=dims) + p.sum(dim=dims)
            tp = inter
            fp = (p * (1.0 - t)).sum(dim=dims)
            fn = ((1.0 - p) * t).sum(dim=dims)

            dice_per_class = (2 * inter + eps) / (denom_dice + eps)
            iou_per_class  = (tp + eps) / (tp + fp + fn + eps)

            # 可选：忽略背景
            if ignore_index is not None and 0 <= ignore_index < num_classes:
                keep = torch.ones(num_classes, dtype=torch.bool, device=device)
                keep[ignore_index] = False
                dice_batch = dice_per_class[keep].mean()
                iou_batch  = iou_per_class[keep].mean()
            else:
                dice_batch = dice_per_class.mean()
                iou_batch  = iou_per_class.mean()

        else:
            # 二分类：sigmoid + 阈值 -> (B,1,H,W)
            probs = torch.sigmoid(logits)
            preds = (probs > threshold).float()

            # 展平计算
            y_true = masks.float().view(masks.size(0), -1)
            y_pred = preds.view(preds.size(0), -1)

            inter = (y_true * y_pred).sum(dim=1)
            denom = y_true.sum(dim=1) + y_pred.sum(dim=1)
            dice_vec = (2 * inter + eps) / (denom + eps)

            tp = inter
            fp = (y_pred * (1.0 - y_true)).sum(dim=1)
            fn = ((1.0 - y_pred) * y_true).sum(dim=1)
            iou_vec = (tp + eps) / (tp + fp + fn + eps)

            dice_batch = dice_vec.mean()
            iou_batch  = iou_vec.mean()

        bsz = images.size(0)
        dice_sum += dice_batch.item() * bsz
        iou_sum  += iou_batch.item()  * bsz
        n_samples += bsz

    avg_dice = dice_sum / max(n_samples, 1)
    avg_iou  = iou_sum / max(n_samples, 1)
    return avg_dice, avg_iou

def train_one_epoch(model, dataloader, criterion, optimizer, lr_scheduler, epoch, device):
    model.train()
    running_loss = 0.0
    # loop = tqdm(dataloader, desc="Training", leave=False)
    # for images, masks in loop:
    for images, masks in dataloader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        
        # loop.set_postfix(loss=loss.item())

    lr_scheduler.step()
    return running_loss / len(dataloader.dataset)

def test(model, path):
    image_roots = [os.path.join(path, 'images')]
    gt_roots = [os.path.join(path, 'masks')]
    test_dataset = ACDCDataset(
        image_roots,
        gt_roots,
        img_transform=img_transform,
        mask_transform=mask_transform,
    )
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4)
    avg_dice, avg_iou = validate(model, test_loader, device, num_classes=4)
    return avg_dice, avg_iou

def best_model(model, test_path, save_path, epoch):
    # global dict_plot
    if (epoch + 1) % 1 == 0:
        dataset_dice, iou = test(model, test_path)
        print('test : ', dataset_dice)
        global best_dice
        if dataset_dice > best_dice:
            best_dice = dataset_dice
            torch.save(model.state_dict(), os.path.join(save_path, 'unet_model-best.pth'))
            print(f'################################################{str(epoch)}_best:{best_dice}')

if __name__ == "__main__":
    batch_size = 32
    num_epochs = 100
    in_channels=3
    out_channels=4
    binarization = False
    torch.cuda.manual_seed(42)
    torch.cuda.set_device(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_dir = "logs/attenunet+ACDC_Pix2Pix"
    # syn_root = "/home/linhai/muworld/BrushNet/BrushNet/logs/brushnet_attn_sobel_contra_neg/checkpoint-200000/trainset_sample_1"
    syn_image = "/home/linhai/muworld/GAN/logs/ACDC/samples"
    syn_mask = "/home/linhai/muworld/GAN/datas/ACDC_processed/masks"
    test_path = "/home/linhai/muworld/datas/ACDC/test/"
    resume_path = None
    # resume_path = "logs/attenunet+controlnet/checkpoints/unet_model.pth"
    checkpoint_dir = os.path.join(log_dir, "checkpoints")

    synthetic_dataset = ACDCDataset(
        [syn_image,], 
        [syn_mask,], 
        img_transform=img_transform,
        mask_transform=mask_transform,
    )
    
    train_dataset = synthetic_dataset
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    # model = UNet(in_channels=in_channels, out_channels=out_channels).to(device)
    model = get_attenunet_model(in_channels=in_channels, out_channels=out_channels).to(device)
    if resume_path is not None:
        model.load_state_dict(torch.load(resume_path, map_location=device))
        print(f"Resumed model from {resume_path}")
    criterion = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=1,
        eta_min=0,
        last_epoch=-1,
    )
    writer = SummaryWriter(log_dir=log_dir)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    best_dice = 0
    for epoch in range(num_epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, lr_scheduler, epoch, device)

        # 写入 TensorBoard
        writer.add_scalar("Loss/train", train_loss, epoch)
        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}")
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, "unet_model.pth") )
        best_model(model, test_path, checkpoint_dir, epoch)
    writer.close()
    
    real_dataset = ACDCDataset(
        [
            "/home/linhai/muworld/datas/ACDC/train/images/",
        ], 
        [
            "/home/linhai/muworld/datas/ACDC/train/masks/",
        ], 
        img_transform=img_transform,
        mask_transform=mask_transform,
    )
    train_dataset = real_dataset
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    criterion = DiceCELoss(to_onehot_y=True, softmax=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=1,
        eta_min=0,
        last_epoch=-1,
    )
    writer = SummaryWriter(log_dir=log_dir)

    for epoch in range(num_epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, lr_scheduler, epoch, device)

        # 写入 TensorBoard
        writer.add_scalar("Loss/train", train_loss, epoch)
        print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}")
        torch.save(model.state_dict(), os.path.join(checkpoint_dir, "unet_model.pth") )
        best_model(model, test_path, checkpoint_dir, epoch)
    writer.close()