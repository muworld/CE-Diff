import os
import torch
from torch.utils.data import DataLoader
from dataset.polyp import PolypDataset
from models.unet import UNet
import torchvision.transforms as transforms
from models.attenunet import get_attenunet_model

transform = transforms.Compose([
    transforms.Resize((384, 384)),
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

@torch.no_grad()
def test_model(model, dataloader, device, binarization=False):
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

if __name__ == "__main__":
    batch_size = 8
    in_channels = 3
    out_channels = 1
    # torch.cuda.manual_seed(998244353)
    torch.cuda.set_device(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "logs/attenunet+polyp-Pix2Pix"
    best_model_path = os.path.join(root, "checkpoints/unet_model-best.pth")

    # model = UNet(in_channels=in_channels, out_channels=out_channels).to(device)
    model = get_attenunet_model(in_channels=in_channels, out_channels=out_channels).to(device)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    print(f"loaded model from {best_model_path}")
    out_path = os.path.join(root, "test.out")
    
    with open(out_path, "a") as f:
        f.write(f"#################real_Testing model: {best_model_path}######################\n")
    
    test_names = ['CVC-300', 'CVC-ClinicDB', 'Kvasir','CVC-ColonDB', 'ETIS-LaribPolypDB', 'test']
    for dataset_name in test_names:
        test_dataset = PolypDataset(
            [f"/home/linhai/muworld/datas/polyp/TestDataset-PVT/{dataset_name}/images"],
            [f"/home/linhai/muworld/datas/polyp/TestDataset-PVT/{dataset_name}/masks"],
            transform=transform
        )
        # test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=4)
        test_dice, test_iou = test_model(model, test_loader, device, binarization=True)
        with open(out_path, "a") as f:
            f.write(f"Test on {dataset_name}: Dice: {test_dice:.4f}, IoU: {test_iou:.4f}\n")

