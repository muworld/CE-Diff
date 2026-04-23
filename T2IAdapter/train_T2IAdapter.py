import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import os
from typing import List, Dict, Any
from datasets.mask_controlnet import MaskControlNetDataset

# 导入 Diffusers 库的核心组件
from diffusers import AutoencoderKL, UNet2DConditionModel, T2IAdapter, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from tqdm.auto import tqdm

if __name__ == "__main__":
    # ------------------------------------------------------------------------------
    # 1. 配置参数
    # ------------------------------------------------------------------------------
    MODEL_NAME = "/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/" # 基础模型路径
    root = "T2IAdapter/"
    log_root = os.path.join(root, "logs/polyp_adapter")
    # log_root = os.path.join(root, "logs/ISIC_adapter")
    os.makedirs(log_root, exist_ok=True)
    ADAPTER_TYPE = 64 # T2IAdapter的输出通道数，通常为64, 128, 256
    TRAIN_BATCH_SIZE = 32
    LEARNING_RATE = 1e-5
    # NUM_TRAIN_EPOCHS = 1
    IMAGE_SIZE = 256
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    MAX_TRAIN_STEPS = 10000  # 训练总步数 (例如 10000 步)
    SAVE_INTERVAL = 2000     # 每隔多少步保存一次检查点
    IMAGE_DIRS = ["/home/linhai/muworld/datas/polyp/TrainDataset-PVT/images/"] 
    MASK_DIRS = ["/home/linhai/muworld/datas/polyp/TrainDataset-PVT/masks/"]
    # IMAGE_DIRS = ["/home/linhai/muworld/datas/ISIC/train/images/"] 
    # MASK_DIRS = ["/home/linhai/muworld/datas/ISIC/train/masks/"]

    # ------------------------------------------------------------------------------
    # 2. 准备模型和组件
    # ------------------------------------------------------------------------------

    # (a) 加载 Stable Diffusion 组件
    vae = AutoencoderKL.from_pretrained(MODEL_NAME, subfolder="vae", torch_dtype=torch.float32).to(DEVICE)
    unet = UNet2DConditionModel.from_pretrained(MODEL_NAME, subfolder="unet", torch_dtype=torch.float32).to(DEVICE)
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(MODEL_NAME, subfolder="text_encoder", torch_dtype=torch.float32).to(DEVICE)

    # (b) 加载或初始化 T2I-Adapter
    # 注意：T2IAdapter的in_channels需要与您数据集中'control'的通道数匹配，这里是3
    adapter = T2IAdapter(
        in_channels=3, 
        channels=[320, 640, 1280, 1280], # UNet的特征图通道数
        num_res_blocks=2, 
    ).to(DEVICE, dtype=torch.float32)

    # ------------------------------------------------------------------------------
    # 3. 冻结所有组件，只训练 T2I-Adapter
    # ------------------------------------------------------------------------------
    def freeze_params(model):
        for param in model.parameters():
            param.requires_grad = False

    freeze_params(vae)
    freeze_params(unet)
    freeze_params(text_encoder)

    DUMMY_PROMPT = "a photo of a polyp"
    # DUMMY_PROMPT = "a photo of a ISIC skin lesion"
    DUMMY_INPUT_IDS = tokenizer(
        DUMMY_PROMPT, 
        padding="max_length", 
        truncation=True, 
        max_length=tokenizer.model_max_length, 
        return_tensors="pt"
    ).input_ids[0]


    train_dataset = MaskControlNetDataset(
        image_dirs=IMAGE_DIRS,
        mask_dirs=MASK_DIRS,
        input_ids=DUMMY_INPUT_IDS,
        size=IMAGE_SIZE,
    )

    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=TRAIN_BATCH_SIZE,
        num_workers=4,
    )

    # ------------------------------------------------------------------------------
    # 5. 训练配置
    # ------------------------------------------------------------------------------
    # 优化器：只传入 T2I-Adapter 的参数
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=LEARNING_RATE,
    )

    # 调度器 (可选)
    # lr_scheduler = ... 

    # 噪声调度器
    noise_scheduler = DDPMScheduler.from_pretrained(
        MODEL_NAME, subfolder="scheduler"
    )

    # ------------------------------------------------------------------------------
    # 6. 训练循环
    # ------------------------------------------------------------------------------
    unet.train()
    adapter.train()
    global_step = 0
    should_stop = False

    for epoch in range(100000):
        if should_stop:
            break

        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}")
        for step, batch in enumerate(progress_bar):
            
            if global_step >= MAX_TRAIN_STEPS:
                should_stop = True
                break
            
            # (a) 数据准备
            # batch['control'] 是 T2I-Adapter 的条件输入 (Mask, [-1, 1])
            # batch['pixel_values'] 是目标图像 (Image, [-1, 1])
            
            pixel_values = batch["pixel_values"].to(DEVICE, dtype=torch.float32)
            control_input = batch["control"].to(DEVICE, dtype=torch.float32)
            input_ids = batch["input_ids"].to(DEVICE, dtype=torch.long)
            
            # (b) 1. 编码文本
            with torch.no_grad():
                encoder_hidden_states = text_encoder(input_ids).last_hidden_state
            
            # (c) 2. 编码图像为潜在表示 (Latents)
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

            # (d) 3. 采样噪声和时间步
            noise = torch.randn_like(latents)
            # 随机采样时间步
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps, 
                (latents.shape[0],), 
                device=DEVICE
            ).long()

            # 添加噪声到潜在表示
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            
            # (e) 4. T2I-Adapter 预测
            adapter_output = adapter(control_input)

            # (f) 5. UNet 预测
            # UNet接收 adapter_output 作为额外的 'down_block_additional_residuals'
            noise_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states,
                down_block_additional_residuals=adapter_output,
            ).sample

            # (g) 6. 计算 L2 损失
            target = noise
            loss = F.mse_loss(noise_pred.float(), target.float(), reduction="mean")
            
            # (h) 7. 反向传播与优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            progress_bar.set_postfix(loss=loss.item(), step=global_step + 1)
            
            global_step += 1

            # (i) 保存检查点 (改为按步数保存)
            if global_step % SAVE_INTERVAL == 0:
                save_path = os.path.join(log_root, f"step_{global_step}")
                os.makedirs(save_path, exist_ok=True)
                adapter.save_pretrained(save_path)
                print(f"\nSaved adapter at step {global_step}")

    # 确保在训练结束时保存最终模型
    if global_step > 0:
        save_path = os.path.join(log_root, f"final_step_{global_step}")
        os.makedirs(save_path, exist_ok=True)
        adapter.save_pretrained(save_path)
        print("Training finished. Final adapter saved.")

    print("Training finished.")