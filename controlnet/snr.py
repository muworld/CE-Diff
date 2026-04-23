import numpy as np
import matplotlib.pyplot as plt
import os
from diffusers import DDPMScheduler  # 或者对应你用的 scheduler class
scheduler = DDPMScheduler.from_pretrained(
    "/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/"
    , subfolder="scheduler",
)
betas = scheduler.betas

# 假设 betas 是长度 T 的 numpy 数组（从 scheduler 或自己构造）
# 例如：betas = noise_scheduler.config.betas if available
save_root = "control_net/logs/polyp-controlnet/loss_result"
betas = np.array(betas)  # shape (T,)
alphas = 1.0 - betas
alpha_cum = np.cumprod(alphas)  # \bar\alpha_t for t=1..T
T = len(betas)

# 插入 t=0 的值（\bar\alpha_0 := 1）
alpha_cum_full = np.concatenate([[1.0], alpha_cum])  # length T+1, index by t

snr = alpha_cum_full / (1.0 - alpha_cum_full + 1e-12)  # shape T+1, t=0..T

w = 1/snr  # W(t) = (1 - \bar\alpha_t) / \bar\alpha_t


# diffs = np.abs(snr - 1.0)
# idx = int(np.argmin(diffs))
# print(f"SNR closest to 1.0 at t={idx}, SNR={snr[idx]:.6f}, W={w[idx]:.6f}")


# 画图
ts = np.arange(0, T+1)
plt.figure(figsize=(8,4))
plt.plot(ts, w)
plt.yscale('log')  # SNR 展示通常用 log-scale 更直观
plt.xlabel('t')
plt.ylabel('W(t) = (1 - bar_alpha_t) / bar_alpha_t')
plt.title('W across timesteps')
plt.grid(True)
plt.savefig(os.path.join(save_root, 'W_vs_t_2.png'), dpi=200, bbox_inches='tight')
plt.close()
