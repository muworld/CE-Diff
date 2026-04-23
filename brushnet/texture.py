import glob
import numpy as np
import cv2
import matplotlib.pyplot as plt

def radial_profile(p):
    h, w = p.shape
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((y - h//2)**2 + (x - w//2)**2).astype(np.int32)
    return np.bincount(r.ravel(), p.ravel()) / np.bincount(r.ravel())

def patch_spec(patch_rgb):
    g = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g -= g.mean()
    F = np.fft.fftshift(np.fft.fft2(g))
    P = (np.abs(F) ** 2)
    return np.log1p(radial_profile(P))

def collect(folder, patch=64, k=8, n=300, seed=0):
    rng = np.random.default_rng(seed)
    files = sorted(glob.glob(folder + "/*.png"))[:n]
    rps = []
    for f in files:
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)  # 384x384 RGB
        for _ in range(k):
            y = rng.integers(0, 384 - patch + 1)
            x = rng.integers(0, 384 - patch + 1)
            rps.append(patch_spec(img[y:y+patch, x:x+patch]))
    return np.stack(rps)

def plot(a, b, la="Baseline", lb="Ours"):
    x = np.arange(a.shape[1])
    def band(r):
        return r.mean(0), np.quantile(r, 0.1, 0), np.quantile(r, 0.9, 0)
    ma, loa, hia = band(a)
    mb, lob, hib = band(b)
    plt.figure(figsize=(8,5))
    plt.plot(x, ma, label=la); plt.fill_between(x, loa, hia, alpha=0.2)
    plt.plot(x, mb, label=lb); plt.fill_between(x, lob, hib, alpha=0.2)
    plt.xlabel("radial frequency bin"); plt.ylabel("log(1+power)")
    plt.title("Local radial power spectrum (mean ± 10–90%)")
    plt.legend(); plt.tight_layout(); 
    plt.savefig("brushnet/tupian/222.png")
    plt.show()

# ==== set paths ====
baseline_dir = "brushnet/logs/Polyp_brushnet_attn_contra_neg_masked_edge_3/checkpoint-150000/sample_2_2"
ours_dir     = "controlnet/logs/polyp-controlnet/samples_2/images"

A = collect(baseline_dir, patch=64, k=8, n=1, seed=0)
B = collect(ours_dir,     patch=64, k=8, n=1, seed=1)
plot(A, B)
