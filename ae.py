import torch
from monai.networks.nets import AutoEncoder

# 直接调用 MONAI 的普通 AE 架构
vanilla_ae = AutoEncoder(
    spatial_dims=3,          # 2D 图像输入
    in_channels=1,           # 比如输入单通道的 CT/MRI
    out_channels=1,          # 输出单通道
    channels=(16, 32, 64),   # 定义每层下采样的通道数
    strides=(2, 2, 2)        # 对应 3 次下采样
)

# 测试一下张量通过模型
dummy_input = torch.randn(1, 1, 256, 256, 256)
recon, latent = vanilla_ae(dummy_input)

print("潜空间形状:", latent.shape)
print("重建图形状:", recon.shape)