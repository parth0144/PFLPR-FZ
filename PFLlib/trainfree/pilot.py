"""
Pilot: training-free federated classifiers on frozen ViT-B/16 features,
with some clients holding noisy labels, and robust per-class weighting.

    python pilot.py Cifar100_dir0.05

Clients send, per class c: count n_kc, feature sum s_kc, sum of squared
norms q_kc (a scalar) and, for the ridge method, the class Gram X_kc^T X_kc.
Features are L2-normalised first.

Methods
  NCM        : FedNCM, cosine to count-weighted class means
  Ridge      : Fed3R, ridge regression from summed Gram / cross terms
  *-Med      : per-class weighted coordinate-wise median of client means (generic robust baseline)
  *-R        : ours, per-class reliability: z_kc = n_kc ||m_kc - mu_c||^2 / v_c,
               crisp weight 0 when z_kc > zmax, consensus re-estimated (3 passes)
  *-RC       : ours + one cleaning round: clients drop samples whose label is
               not in the top-5 of the robust NCM, then resend statistics
  *-Oracle   : true labels everywhere (upper bound)
Metric: accuracy on the union of all clients' (clean) test sets, i.e. global
accuracy as in FedCOF / Fed3R.
"""
import sys, os
import numpy as np

split = sys.argv[1] if len(sys.argv) > 1 else "Cifar100_dir0.05"
here = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(here, "feats", f"{split}.npz"))
K = len([k for k in D.files if k.startswith("tr_x_")])
norm = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-8)
TRX = [norm(D[f"tr_x_{k}"]) for k in range(K)]
TRY = [D[f"tr_y_{k}"] for k in range(K)]
TEX = norm(np.concatenate([D[f"te_x_{k}"] for k in range(K)]))
TEY = np.concatenate([D[f"te_y_{k}"] for k in range(K)])
C = int(max(y.max() for y in TRY)) + 1
d = TRX[0].shape[1]


def add_noise(ratio, rate, seed):
    """Same scheme as the PFLlib runs (clientbase.py)."""
    noisy = set(np.random.RandomState(seed).permutation(K)[:int(round(ratio * K))].tolist())
    ys = []
    for k in range(K):
        y = TRY[k].copy()
        if k in noisy:
            rng = np.random.RandomState(seed * 1000 + k)
            flip = rng.rand(len(y)) < rate
            shift = rng.randint(1, C, size=len(y))
            y[flip] = (y[flip] + shift[flip]) % C
        ys.append(y)
    return ys, noisy


def stats(ys, keep=None):
    n = np.zeros((K, C)); s = np.zeros((K, C, d)); q = np.zeros((K, C))
    for k in range(K):
        X, y = TRX[k], ys[k]
        if keep is not None:
            X, y = X[keep[k]], y[keep[k]]
        np.add.at(n[k], y, 1)
        np.add.at(s[k], y, X)
        np.add.at(q[k], y, (X ** 2).sum(1))
    return n, s, q


def grams(ys, keep=None):
    """per-client, per-class Gram matrices are big (K*C*d*d); keep per-client lists of (class, X)."""
    out = []
    for k in range(K):
        X, y = TRX[k], ys[k]
        if keep is not None:
            X, y = X[keep[k]], y[keep[k]]
        out.append((X, y))
    return out


def reliability(n, s, q, zmax=4.0, passes=3):
    """crisp per-(client, class) weights in {0,1}; returns w (K, C)."""
    w = (n > 0).astype(float)
    m = s / n.clip(1)[..., None]
    v_kc = (q / n.clip(1)) - (m ** 2).sum(-1)              # within-class variance (trace) per client
    for _ in range(passes):
        nw = n * w
        mu = (nw[..., None] * m).sum(0) / nw.sum(0).clip(1e-8)[:, None]    # (C, d)
        dist2 = ((m - mu[None]) ** 2).sum(-1)                               # (K, C)
        # robust per-class scale: median within-class variance over holders with >= 5 images
        v = np.array([np.median(v_kc[(n[:, c] >= 5), c]) if (n[:, c] >= 5).any() else np.median(v_kc[n[:, c] > 0, c])
                      for c in range(C)])
        z = n * dist2 / v.clip(1e-8)[None]
        w = ((n > 0) & (z <= zmax)).astype(float)
        # never drop every holder of a class
        for c in range(C):
            if w[:, c].sum() == 0:
                w[n[:, c] > 0, c] = 1.0
    return w


def median_means(n, s):
    m = s / n.clip(1)[..., None]
    mu = np.zeros((C, d))
    for c in range(C):
        h = n[:, c] > 0
        mu[c] = np.median(m[h, c], axis=0) if h.any() else 0
    return mu


def ncm_acc(mu):
    mu = norm(mu)
    return (np.argmax(TEX @ mu.T, 1) == TEY).mean()


def ridge_acc(ys, w=None, keep=None, lam=0.1):
    G = lam * np.eye(d); B = np.zeros((d, C))
    for k, (X, y) in enumerate(grams(ys, keep)):
        if w is not None:
            sw = w[k][y]                     # per-sample weight from its (client, class) weight
            X = X * np.sqrt(sw)[:, None]
            Y = np.eye(C)[y] * np.sqrt(sw)[:, None]
        else:
            Y = np.eye(C)[y]
        G += X.T @ X; B += X.T @ Y
    W = np.linalg.solve(G, B)
    return (np.argmax(TEX @ W, 1) == TEY).mean()


def clean_keep(ys, mu, top=5):
    mu = norm(mu); keep = []
    for k in range(K):
        sc = TRX[k] @ mu.T
        topk = np.argsort(-sc, 1)[:, :top]
        keep.append((topk == ys[k][:, None]).any(1))
    return keep


def run(ratio, rate, seed):
    ys, noisy = add_noise(ratio, rate, seed)
    r = {}
    n0, s0, _ = stats(TRY)
    r["NCM-Oracle"] = ncm_acc(s0.sum(0) / n0.sum(0).clip(1)[:, None])
    r["Ridge-Oracle"] = ridge_acc(TRY)
    n, s, q = stats(ys)
    r["NCM"] = ncm_acc(s.sum(0) / n.sum(0).clip(1)[:, None])
    r["Ridge"] = ridge_acc(ys)
    r["NCM-Med"] = ncm_acc(median_means(n, s))
    w = reliability(n, s, q)
    mu_r = (w[..., None] * s).sum(0) / (w * n).sum(0).clip(1)[:, None]
    r["NCM-R"] = ncm_acc(mu_r)
    r["Ridge-R"] = ridge_acc(ys, w=w)
    keep = clean_keep(ys, mu_r)
    n2, s2, q2 = stats(ys, keep)
    w2 = reliability(n2, s2, q2)
    r["NCM-RC"] = ncm_acc((w2[..., None] * s2).sum(0) / (w2 * n2).sum(0).clip(1)[:, None])
    r["Ridge-RC"] = ridge_acc(ys, w=w2, keep=keep)
    # detection quality of the per-(client,class) weights: share of fake-holder
    # rows dropped vs share of clean rows dropped
    fake = np.zeros((K, C), bool); clean_rows = (n > 0).copy()
    for k in noisy:
        fake[k] = (n[k] > 0) & (n0[k] == 0)
        clean_rows[k] = False
    r["drop_fake"] = 1 - w[fake].mean() if fake.any() else np.nan
    r["drop_clean"] = 1 - w[clean_rows].mean()
    return r


if __name__ == "__main__":
    print(f"{split}: {K} clients, {C} classes, dim {d}, test {len(TEY)}")
    settings = [(0.3, 0.5), (0.3, 0.8), (0.5, 0.5)]
    for ratio, rate in settings:
        rows = [run(ratio, rate, sd) for sd in (0, 1, 2)]
        print(f"\n== {int(ratio*100)}% noisy clients, {int(rate*100)}% of their labels flipped (3 noise seeds) ==")
        for key in rows[0]:
            vals = np.array([r[key] for r in rows]) * 100
            print(f"  {key:13s} {vals.mean():6.2f} +/- {vals.std(ddof=1):4.2f}")
