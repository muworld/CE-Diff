import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureEncoder(nn.Module):
    def __init__(
        self,
        in_channels=1280,
        pool="adaptiveavg",   # "avg", "adaptiveavg", "flatten"
        proj_dim=256,
        normalize=True
    ):
        super().__init__()
        self.normalize = normalize
        self.pool = pool

        # pooling -> produce vector of size in_channels
        if pool == "adaptiveavg":
            self.pool_layer = nn.AdaptiveAvgPool2d((1, 1))
        elif pool == "avg":
            self.pool_layer = nn.AvgPool2d(kernel_size=6)  # assumes H=W=6
        elif pool == "flatten":
            self.pool_layer = None
        else:
            raise ValueError(f"unknown pool {pool}")

        # projector
        if pool == "flatten":
            flatten_dim = in_channels * 6 * 6
            self.projector = nn.Linear(flatten_dim, proj_dim)
        else:
            self.projector = nn.Linear(in_channels, proj_dim)

    def forward(self, x):
        """
        x: (B, C, H, W) e.g. (B,1280,6,6)
        returns: normalized embeddings (B, proj_dim)
        """
        
        if self.pool == "flatten":
            x = x.view(x.size(0), -1)  # (B, C*H*W)
        else:
            x = self.pool_layer(x)     # (B, C, 1, 1)
            x = x.view(x.size(0), -1)  # (B, C)

        z = self.projector(x)          # (B, proj_dim)
        if self.normalize:
            z = F.normalize(z, p=2, dim=1)
        return z


def nt_xent_loss(z_i, z_j, temperature=0.07, eps=1e-8):
    """
    NT-Xent loss for a batch of paired embeddings (z_i, z_j).
    z_i, z_j: (B, D) normalized embeddings (L2 norm = 1)
    returns scalar loss (averaged over 2B positives)
    """
    assert z_i.shape == z_j.shape
    B = z_i.shape[0]
    z = torch.cat([z_i, z_j], dim=0)  # (2B, D)
    sim = torch.matmul(z, z.T)         # (2B, 2B) cosine similarities (since normalized)
    # optionally scale by 1/temperature
    sim = sim / temperature

    # mask out self-similarity
    mask = (~torch.eye(2 * B, dtype=torch.bool, device=sim.device)).float()

    # numerator: exp(sim(i, positive)) where positive is offset by B
    positives = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(sim.device)
    pos_sim = sim[torch.arange(2 * B), positives]  # (2B,)

    exp_sim = torch.exp(sim) * mask
    denom = exp_sim.sum(dim=1) + eps  # (2B,)

    loss = -torch.log(torch.exp(pos_sim) / denom)
    return loss.mean()

def self_contrastive_loss(embeddings: torch.Tensor, pos_embeddings: torch.Tensor = None, tau: float = 0.1) -> torch.Tensor:
    """
    if pos_embeddings = None : 正样本 = 自己
    
    Args:
        embeddings: Tensor of shape (B, D)
        tau: 温度系数 (default=0.1)
    
    Returns:
        loss: scalar tensor
    """
    B, D = embeddings.shape

    # 归一化，避免模长影响
    embeddings = F.normalize(embeddings, dim=-1)  # (B, D)

    # 相似度矩阵 (B, B)
    sim_matrix = torch.matmul(embeddings, embeddings.T) / tau

    if pos_embeddings is not None:
        pos_embeddings = F.normalize(pos_embeddings, dim=-1)  # (B, D)
        positives = torch.sum(embeddings * pos_embeddings, dim=-1) / tau  # (B,)
    else:
        positives = torch.diag(sim_matrix)  # (B,)

    # 分母 = log(sum(exp(sim)))
    exp_sim = torch.exp(sim_matrix)

    # 去掉自身 (只留负样本在分母里)
    mask = torch.ones_like(exp_sim, dtype=torch.bool)
    mask.fill_diagonal_(0)

    negatives_sum = exp_sim[mask].view(B, B-1).sum(dim=-1)  # (B,)

    numerator = torch.exp(positives)  # (B,)
    denominator = numerator + negatives_sum  # (B,)

    loss = -torch.log(numerator / denominator).mean()

    return loss

# --------------------------
# Usage example
# --------------------------
if __name__ == "__main__":
    B = 8
    C = 1280
    H = W = 6
    x = torch.randn(B, C, H, W)  # sample feature maps

    encoder = FeatureEncoder(in_channels=C, pool="adaptiveavg", proj_dim=256)
    z = encoder(x)  # (B, 256), already normalized

    loss = self_contrastive_loss(z)
    print("z shape:", z.shape, "loss:", loss.item())


class LatentEncoder(nn.Module):
    def __init__(self, in_dim: int, embed_dim: int = 512, hidden_dim: int = 512,
                 ds_mode: str = "conv"):  # ds_mode: "conv" | "avg" | "none"
        super().__init__()

        self.ds_mode = ds_mode

        # 第一阶段：1x1降/升通道 + BN + GELU
        self.conv1 = nn.Conv2d(in_dim, hidden_dim, kernel_size=1, bias=False)
        # self.bn1   = nn.BatchNorm2d(hidden_dim)
        # self.act1  = nn.GELU()

        self.down = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False)
        # 池化聚合 + 线性投影头
        self.pool = nn.AdaptiveAvgPool2d(2)  # -> [B, embed_dim, 1, 1]
        self.head = nn.Linear(embed_dim * 4, embed_dim * 4)  # 投影头



    def forward(self, h):
        """
        h: [B, D, H, W]
        return:
          z: [B, E]  (L2 normalized)
          tau: 标量张量
        """
        x = self.conv1(h)

        x = self.pool(x).flatten(1)            # [B, embed_dim]
        x = self.head(x)                       # [B, embed_dim]
        z = F.normalize(x, dim=1)              # L2 归一化
        return z