"""Extract frozen ViT-B/16 (ImageNet-1k) features for every client of a PFLlib split.
Usage: python extract.py Cifar100_dir0.05
Writes trainfree/feats/<split>.npz with keys tr_x_<k>, tr_y_<k>, te_x_<k>, te_y_<k>."""
import os, sys, time
import numpy as np, torch, torch.nn.functional as F, torchvision

split = sys.argv[1]
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset", split)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = torchvision.models.vit_b_16(weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1)
m.heads = torch.nn.Identity()
m.eval().to(dev)
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

@torch.no_grad()
def feats(x):
    out = []
    for i in range(0, len(x), 128):
        b = torch.from_numpy(x[i:i + 128]).to(dev) * 0.5 + 0.5          # PFLlib stores [-1, 1]
        b = F.interpolate(b, size=224, mode="bilinear", align_corners=False)
        out.append(m((b - mean) / std).float().cpu())
    return torch.cat(out).numpy().astype(np.float32)

res, t0 = {}, time.time()
n_clients = len([f for f in os.listdir(os.path.join(root, "train")) if f.endswith(".npz")])
for k in range(n_clients):
    for part, tag in (("train", "tr"), ("test", "te")):
        d = np.load(os.path.join(root, part, f"{k}.npz"), allow_pickle=True)["data"].item()
        res[f"{tag}_x_{k}"] = feats(d["x"])
        res[f"{tag}_y_{k}"] = d["y"].astype(np.int64)
    print(f"client {k} done, {time.time() - t0:.0f}s", flush=True)
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "feats", f"{split}.npz"), **res)
print("saved")
