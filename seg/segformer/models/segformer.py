# segformer/models/segformer.py
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import SegformerForSemanticSegmentation, SegformerConfig
except Exception as e:
    raise ImportError(
        "未找到 transformers，请先安装：pip install 'transformers>=4.40'"
    ) from e


class _SegFormerWrapper(nn.Module):
    """
    轻量封装：
    - 支持任意 in_channels / out_channels
    - forward(x) 输出大小与输入一致 (H, W)
    - out_channels == 1 时返回 sigmoid 概率图，便于配合 BCELoss
    - out_channels > 1 时返回 softmax 概率图（如改用 CrossEntropyLoss，请改为返回 logits）
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        backbone: str = "nvidia/segformer-b0-finetuned-ade-512-512",
        pretrained: bool = True,
        upsample_mode: str = "bilinear",
    ):
        super().__init__()
        self.out_channels = out_channels
        self.upsample_mode = upsample_mode

        if pretrained:
            # 直接加载预训练；num_labels 覆盖分类头；尺寸/通道不匹配时忽略相应权重
            self.backbone = SegformerForSemanticSegmentation.from_pretrained(
                backbone,
                num_labels=out_channels,
                ignore_mismatched_sizes=True,
            )
            enc_in = 3  # 预训练权重默认期望 3 通道
        else:
            cfg = SegformerConfig.from_pretrained(backbone)
            cfg.num_channels = in_channels
            cfg.num_labels = out_channels
            self.backbone = SegformerForSemanticSegmentation(cfg)
            enc_in = cfg.num_channels

        # 输入通道适配：in_channels -> enc_in (通常为3)，以继续利用预训练权重
        if in_channels != enc_in:
            self.input_adapter = nn.Conv2d(in_channels, enc_in, kernel_size=3, padding=1)
        else:
            self.input_adapter = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        输入:
            x: (B, C, H, W)
        输出:
            out_channels == 1: (B, 1, H, W) 概率图 (sigmoid)
            out_channels > 1: (B, K, H, W) 概率图 (softmax)
        """
        B, C, H, W = x.shape
        x = self.input_adapter(x)
        out = self.backbone(pixel_values=x)
        logits = out.logits  # (B, out_channels, H/4, W/4)

        # 上采样回输入大小
        logits_up = F.interpolate(logits, size=(H, W), mode=self.upsample_mode, align_corners=False)

        if self.out_channels == 1:
            # 训练脚本使用 BCELoss，因此这里直接返回 sigmoid 后的概率图
            prob = torch.sigmoid(logits_up)
            return prob
        else:
            return logits_up


def get_segformer_model(in_channels: int, out_channels: int, pretrained=True,) -> nn.Module:
    """
    直接供主训练脚本调用：
        model = get_segformer_model(in_channels, out_channels).to(device)
    """
    return _SegFormerWrapper(
        in_channels=in_channels,
        out_channels=out_channels,
        backbone="nvidia/segformer-b0-finetuned-ade-512-512",  # 可换 b0~b5
        pretrained=pretrained,
        upsample_mode="bilinear",
    )
