from diffusers import BrushNetModel
from models.contra_loss import FeatureEncoder
import torch
import os
import json
class BrushNetModelCustom(BrushNetModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Add a feature encoder for contrastive loss
        self.feature_encoder = FeatureEncoder(
            in_channels=self.brushnet_mid_block.out_channels,
            pool="adaptiveavg",
            proj_dim=256,
            normalize=True
        )
    def forward(self, *args, **kwargs):
        kwargs["return_dict"] = True
        brushnet_output = super().forward(*args, **kwargs)
        mid_block_res_sample = brushnet_output.mid_block_res_sample
        mid_residual_feature = self.feature_encoder(mid_block_res_sample)
        return brushnet_output, mid_residual_feature
    
    @classmethod
    def from_pretrained(cls, pretrained_model_path, subfolder=None, **kwargs):
        # ① 读取 config.json
        config_file = os.path.join(
            pretrained_model_path,
            subfolder if subfolder else "",
            "config.json"
        )
        with open(config_file, "r") as f:
            config = json.load(f)

        # 加入用户自定义字段
        config.update(kwargs)

        # ② 创建模型（构建自定义模块）
        model = cls(**config)

        # ③ 加载权重（strict=False！）
        weights_file = os.path.join(
            pretrained_model_path,
            subfolder if subfolder else "",
            "diffusion_pytorch_model.safetensors"
        )
        if weights_file.endswith(".safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(weights_file)
        else:
            state_dict = torch.load(weights_file, map_location="cpu")

        model.load_state_dict(state_dict, strict=False)
        return model