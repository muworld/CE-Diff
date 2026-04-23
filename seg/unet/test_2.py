import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch.nn.functional as F
from models.attenunet import get_attenunet_model

def load_img(path, size=384):
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size), Image.BILINEAR)
    img = np.array(img) / 255.0
    img = torch.tensor(img).permute(2, 0, 1).unsqueeze(0)
    return img.float()

def load_mask(path, size=384):
    mask = Image.open(path).convert("L")
    mask = mask.resize((size, size), Image.NEAREST)
    mask = (np.array(mask) > 127.5).astype(np.float32)
    mask = torch.tensor(mask).unsqueeze(0).unsqueeze(0)
    return mask.float()

def dice_loss(pred, target, eps=1e-7):
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    dice = 2 * intersection / (union + eps)
    return 1 - dice, dice

def save_pred(pred_tensor, save_path):
    # pred_tensor: [1,1,H,W], float tensor
    pred_np = pred_tensor.squeeze().cpu().numpy()
    pred_np = (pred_np * 255).astype(np.uint8)   
    Image.fromarray(pred_np).save(save_path)

if __name__ == "__main__":
    in_channels = 3
    out_channels = 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = "logs/attenunet"
    best_model_path = os.path.join(root, "checkpoints/unet_model-best.pth")
    label_path = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks/108.png"
    image_root = "/home/linhai/muworld/diffusers/SDv1_5/logs/polyp_lora/step-10000/save_image"
    log_root = "./seg_results"
    os.makedirs(log_root, exist_ok=True)

    # 创建分割结果保存目录
    seg_save_root = os.path.join(log_root, "pred_masks")
    os.makedirs(seg_save_root, exist_ok=True)

    # 加载模型
    model = get_attenunet_model(in_channels=in_channels, out_channels=out_channels).to(device)
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    print(f"loaded model from {best_model_path}")

    # 加载 label
    label = load_mask(label_path).to(device)
    label_arr = label.squeeze().cpu().numpy() * 255
    Image.fromarray(label_arr.astype(np.uint8)).save(os.path.join(seg_save_root, "label.png"))
    print(f"Saved label mask to {os.path.join(seg_save_root, 'label.png')}")

    # 获取所有 t 对应的图片
    png_files = [f for f in os.listdir(image_root) if f.endswith(".png")]
    png_files = sorted(png_files, key=lambda x: int(x.split(".")[0]))

    t_list = []
    dice_list = []

    out_file = os.path.join(log_root, "dice_result.txt")
    f = open(out_file, "w")

    for fname in png_files:
        t_str = fname.split(".")[0]
        t = int(t_str)

        img_path = os.path.join(image_root, fname)
        img = load_img(img_path).to(device)

        # 推理
        with torch.no_grad():
            pred = model(img)
            pred = (pred > 0.5).float()

        loss, dice_score = dice_loss(pred, label)
        t_list.append(t)
        dice_list.append(dice_score.item())

        f.write(f"{t},{dice_score.item()}\n")
        print(f"t={t}: dice={dice_score.item():.4f}")

        # 保存预测分割结果
        save_path = os.path.join(seg_save_root, f"{t}.png")
        save_pred(pred, save_path)

    f.close()
    print(f"Saved dice results to {out_file}")
    print(f"Saved predicted masks to {seg_save_root}")

    # 绘图
    plt.figure(figsize=(8, 5))
    plt.plot(t_list, dice_list, marker='o')
    plt.xlabel("t (Timestep)")
    plt.ylabel("Dice Score")
    plt.title("Dice vs Timestep")
    plt.grid(True)

    plot_path = os.path.join(log_root, "dice_plot.png")
    plt.savefig(plot_path)
    print(f"Saved plot to {plot_path}")
