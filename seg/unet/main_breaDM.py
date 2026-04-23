import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# print(f"kill -9 {os.getpid()}", flush=True)
import torch
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.tensorboard import SummaryWriter  
from dataset.polyp import PolypDataset
from models.unet import UNet
import torchvision.transforms as transforms
from tqdm import tqdm
from dataset.sampler import BalancedBatchSampler
from models.attenunet import get_attenunet_model

transform = transforms.Compose([
    transforms.Resize((384,384)),
    transforms.ToTensor(),
])


def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = y_true.view(-1)
    y_pred_f = y_pred.view(-1)
    intersection = (y_true_f * y_pred_f).sum()
    return (2. * intersection + smooth) / (y_true_f.sum() + y_pred_f.sum() + smooth)

def iou_score(y_true, y_pred, smooth=1e-6):
    y_true_f = y_true.view(-1)
    y_pred_f = y_pred.view(-1)
    intersection = (y_true_f * y_pred_f).sum()
    union = y_true_f.sum() + y_pred_f.sum() - intersection
    return (intersection + smooth) / (union + smooth)

def validate(model, dataloader, device, binarization=False):
    model.eval()
    dice_score = 0.0
    iou_score_total = 0.0
    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            
            if binarization:                    # 二值化预测
                masks = (masks > 0.5).float()
                preds = (outputs > 0.5).float()  
            else:
                preds = outputs

            dice_score += dice_coef(masks, preds) * images.size(0)
            iou_score_total += iou_score(masks, preds) * images.size(0)

    dataset_size = len(dataloader.dataset)
    avg_dice = dice_score / dataset_size
    avg_iou = iou_score_total / dataset_size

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
    test_dataset = PolypDataset(
        image_roots,
        gt_roots,
        transform=transform,
        binarization=False,
    )
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4)
    avg_dice, avg_iou = validate(model, test_loader, device, binarization=True)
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
    batch_size = 64
    num_epochs = 200
    in_channels=3
    out_channels=1
    binarization = False
    # torch.cuda.manual_seed(42)
    torch.cuda.set_device(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_dir = "logs/attenunet+breaDM-ours"
    # syn_root = "/home/linhai/muworld/BrushNet/BrushNet/logs/brushnet_attn_sobel_contra_neg/checkpoint-200000/trainset_sample_1"
    syn_root = "/home/linhai/muworld/BrushNet/BrushNet/logs/BreaDM_brushnet_attn_contra_neg_masked_edge/checkpoint-340000/trainset_sample_1"
    test_path = "/home/linhai/muworld/datas/BreaDM-seg/test/"
    resume_path = None
    # resume_path = "logs/attenunet+controlnet/checkpoints/unet_model.pth"
    checkpoint_dir = os.path.join(log_dir, "checkpoints")

    synthetic_dataset = PolypDataset(
        [os.path.join(syn_root, "images"),
        ], 
        [os.path.join(syn_root, "masks"),
        ], 
        transform=transform,
        binarization=binarization,
    )
    
    train_dataset = synthetic_dataset
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    # model = UNet(in_channels=in_channels, out_channels=out_channels).to(device)
    model = get_attenunet_model(in_channels=in_channels, out_channels=out_channels).to(device)
    if resume_path is not None:
        model.load_state_dict(torch.load(resume_path, map_location=device))
        print(f"Resumed model from {resume_path}")
    criterion = torch.nn.BCELoss()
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
    
    real_dataset = PolypDataset(
        [
            "/home/linhai/muworld/datas/BreaDM-seg/train/images/",
        ], 
        [
            "/home/linhai/muworld/datas/BreaDM-seg/train/masks/",
        ], 
        transform=transform,
        binarization=binarization,
    )
    train_dataset = real_dataset
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    criterion = torch.nn.BCELoss()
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