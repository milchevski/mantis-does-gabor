"""Plot the N most Gabor-like convolution kernels of MantisV2.

Pipeline (run download_mantis.py first, so the weights are in the Hugging Face cache):
  1. Load MantisV2 at a pinned revision and take the kernels of its two Conv1d layers (256 x 41 taps each).
  2. Keep the filter-like kernels: per layer, those above the largest gap in the sorted kernel L2 norms.
  3. Fit each kernel with a 1-D Gabor  g(n) = exp(-(n-mu)^2 / (2 sigma^2)) * [a cos(2 pi f (n-mu)) + b sin(2 pi f (n-mu))]
     (grid search over mu, sigma, f with closed-form a, b; then nonlinear least-squares refinement).
  4. Score each kernel against its fitted Gabor:
       time : |cosine similarity| of the taps                              (higher = better)
       freq : Wasserstein-1 distance between normalized power spectra      (lower = better)
     score = mean of the two percentile ranks over all filter kernels (1 = best on both).
  5. Plot the top N: taps with the fitted Gabor, and both power spectra.
     With --gif, also write an animated GIF with one frame per kernel (1.5 s each).

Usage: python gabor_top_kernels.py [N] [--gif]   (default N = 40)
       writes best{N}_gabor_kernels.png (and best{N}_gabor_kernels.gif)
"""
import io
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from scipy.optimize import least_squares

CHECKPOINT = "paris-noah/MantisV2"
REVISION = "8f6ca35cb54ab14b120618943c6fca5ddf5a76a6"   # pinned commit (printed by download_mantis.py)
NFFT = 256                                             # zero-padded FFT length for the spectra
N_TAPS = 41
n = np.arange(N_TAPS)
freqs = np.fft.rfftfreq(NFFT)


# ---------------------------------------------------------------- 1. kernels
def load_conv_kernels():
    """Return {layer_name: (256, 41) array} for the Conv1d layers of MantisV2."""
    try:
        from mantis.architecture import MantisV2
    except ImportError:
        sys.exit("Package missing: run `pip install mantis-tsfm` (see download_mantis.py)")
    net = MantisV2(device="cpu").from_pretrained(CHECKPOINT, revision=REVISION)
    return {name: m.weight.detach().numpy()[:, 0, :]
            for name, m in net.named_modules() if isinstance(m, torch.nn.Conv1d)}


# ---------------------------------------------------------------- 2. filter-like kernels
def filter_mask(W):
    """True for kernels above the largest gap in the sorted L2 norms."""
    norm = np.linalg.norm(W, axis=1)
    s = np.sort(norm); g = np.argmax(np.diff(s))
    return norm > (s[g] + s[g + 1]) / 2


# ---------------------------------------------------------------- 3. Gabor fit
def gabor(p):
    mu, sig, f, a, b = p
    env = np.exp(-(n - mu) ** 2 / (2 * sig ** 2)); ph = 2 * np.pi * f * (n - mu)
    return env * (a * np.cos(ph) + b * np.sin(ph))

def fit_gabors(W):
    """Least-squares Gabor fit per kernel. Returns (K, 5) array: mu, sigma, f, a, b."""
    mu, sig, f = [g.ravel() for g in np.meshgrid(np.arange(0, N_TAPS, 1.0), np.geomspace(0.7, 40, 18),
                                                 np.linspace(0, 0.5, 51), indexing="ij")]
    env = np.exp(-(n[None] - mu[:, None]) ** 2 / (2 * sig[:, None] ** 2))
    ph = 2 * np.pi * f[:, None] * (n[None] - mu[:, None])
    C, S = env * np.cos(ph), env * np.sin(ph)                       # cos / sin atoms on the grid
    cc, ss, cs = (C * C).sum(1), (S * S).sum(1), (C * S).sum(1)
    det = cc * ss - cs ** 2
    valid = det > 1e-10 * np.maximum(cc * ss, 1e-30)                # f ~ 0: sin atom vanishes
    WC, WS = W @ C.T, W @ S.T
    with np.errstate(divide="ignore", invalid="ignore"):
        cap2 = np.where(valid, (ss * WC ** 2 + cc * WS ** 2 - 2 * cs * WC * WS) / det, 0)   # energy, 2 atoms
        cap1 = np.where(cc > 0, WC ** 2 / cc, 0)                                          # energy, cos only
    cap = np.maximum(cap2, cap1)
    out = []
    for i, w in enumerate(W):
        g = np.argmax(cap[i])
        if cap2[i, g] >= cap1[i, g] and valid[g]:
            a = (ss[g] * WC[i, g] - cs[g] * WS[i, g]) / det[g]; b = (cc[g] * WS[i, g] - cs[g] * WC[i, g]) / det[g]
        else:
            a, b = WC[i, g] / cc[g], 0.0
        r = least_squares(lambda p: gabor(p) - w, [mu[g], sig[g], f[g], a, b],
                          bounds=([-5, 0.5, 0, -np.inf, -np.inf], [N_TAPS + 4, 80, 0.5, np.inf, np.inf]))
        out.append(r.x)
    return np.array(out)


# ---------------------------------------------------------------- 4. scores
def power_dist(x):
    p = np.abs(np.fft.rfft(x, NFFT, axis=-1)) ** 2
    return p / p.sum(axis=-1, keepdims=True)

def wasserstein1(P, Q):
    return np.abs(np.cumsum(P, axis=-1) - np.cumsum(Q, axis=-1)).sum(axis=-1) * (freqs[1] - freqs[0])

def pct_rank(x, higher_better):
    order = np.argsort(-x if higher_better else x)
    r = np.empty(len(x)); r[order] = np.arange(len(x))
    return 1 - r / (len(x) - 1)


# ---------------------------------------------------------------- 5. plot
def plot_top(top, W, G, P, Q, tcos, dist, prm, tag, out):
    N = len(top); cols = 2; rows = int(np.ceil(N / cols)); GAP = 0.25; H = 2.5 * rows
    fig, axes = plt.subplots(rows, 3 * cols - 1, figsize=(11.5 + 2.5 * GAP, H), squeeze=False,
                             gridspec_kw={"width_ratios": ([1.15, 1, GAP] * cols)[:-1]})
    for ax in axes[:, 2::3].ravel(): ax.axis("off")                 # blank spacer column
    for r, k in enumerate(top):
        L, i = tag[k]; mu, s, f = prm[k, :3]
        rr, cc = divmod(r, cols); at, af = axes[rr, 3 * cc], axes[rr, 3 * cc + 1]
        at.axhline(0, color="0.8", lw=0.6)
        at.plot(n, W[k], color="C0" if L == 0 else "C2", lw=1.2); at.plot(n, G[k], color="k", lw=1.0, ls="--")
        at.set_title(f"{r+1}. conv{L} #{i}   Gabor f = {f:.2f}, σ = {s:.1f}\ntime |cos| = {tcos[k]:.2f}", fontsize=9)
        at.set_xticks([0, 20, 40]); at.set_xlim(0, 40); at.tick_params(labelsize=7)
        lim = 1.15 * np.abs(W[k]).max(); at.set_ylim(-lim, lim)
        af.plot(freqs, Q[k], color="k", lw=1.1); af.plot(freqs, P[k], color="C3", lw=1.1, ls="--")
        af.set_title(f"\nfreq W1 = {dist[k]:.3f}", fontsize=9)
        af.set_xlim(0, 0.5); af.set_ylim(bottom=0); af.set_xticks([0, 0.25, 0.5]); af.tick_params(labelsize=7)
    for r in range(N, rows * cols):
        rr, cc = divmod(r, cols); axes[rr, 3 * cc].axis("off"); axes[rr, 3 * cc + 1].axis("off")
    fig.legend(handles=[Line2D([], [], color="C0", lw=1.2, label="conv0 kernel"),
                        Line2D([], [], color="C2", lw=1.2, label="conv1 kernel"),
                        Line2D([], [], color="k", lw=1.0, ls="--", label="fitted Gabor"),
                        Line2D([], [], color="k", lw=1.1, label="Gabor power spectrum"),
                        Line2D([], [], color="C3", lw=1.1, ls="--", label="kernel power spectrum")],
               loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.suptitle(f"Top {N} most Gabor-like filter kernels (both layers; time |cos| + frequency W1, mean of ranks)",
                 x=0.01, y=1 - 0.12 / H, ha="left", va="top", fontsize=11)
    fig.tight_layout(rect=(0, 0.6 / H, 1, 1 - 0.5 / H))
    fig.savefig(out, dpi=100); plt.close(fig)


def make_gif(top, W, G, P, Q, tcos, dist, score, prm, tag, out, sec=1.5):
    from PIL import Image
    frames = []
    for r, k in enumerate(top, 1):
        L, i = tag[k]; mu, s, f = prm[k, :3]; col = "C0" if L == 0 else "C2"
        fig, (at, af) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
        at.axhline(0, color="0.8", lw=0.6)
        at.plot(n, W[k], color=col, lw=1.5); at.plot(n, G[k], color="k", lw=1.2, ls="--")
        at.set_title(f"time |cos| = {tcos[k]:.2f}", fontsize=10)
        at.set_xlabel("tap"); at.set_xticks([0, 10, 20, 30, 40]); at.set_xlim(0, 40)
        lim = 1.15 * np.abs(W[k]).max(); at.set_ylim(-lim, lim)
        af.plot(freqs, Q[k], color="k", lw=1.3); af.plot(freqs, P[k], color="C3", lw=1.3, ls="--")
        af.set_title(f"freq W1 = {dist[k]:.3f}", fontsize=10)
        af.set_xlabel("frequency (cycles/sample)"); af.set_xlim(0, 0.5); af.set_ylim(bottom=0)
        fig.suptitle(f"#{r} of {len(top)}:  conv{L} kernel #{i}   —   Gabor f = {f:.2f}, σ = {s:.1f}, μ = {mu:.1f}"
                     f"   (score {score[k]:.2f})", fontsize=11, x=0.02, ha="left")
        fig.legend(handles=[Line2D([], [], color=col, lw=1.5, label=f"conv{L} kernel"),
                            Line2D([], [], color="k", lw=1.2, ls="--", label="fitted Gabor"),
                            Line2D([], [], color="k", lw=1.3, label="Gabor power spectrum"),
                            Line2D([], [], color="C3", lw=1.3, ls="--", label="kernel power spectrum")],
                   loc="lower center", ncol=4, fontsize=8.5, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 0.92))
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=100); plt.close(fig)
        frames.append(Image.open(buf).convert("RGB").quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(sec * 1000), loop=0, optimize=True)


def main():
    args = [a for a in sys.argv[1:] if a != "--gif"]
    N = int(args[0]) if args else 40
    W, tag = [], []
    for L, (name, K) in enumerate(load_conv_kernels().items()):
        idx = np.where(filter_mask(K))[0]
        print(f"{name}: {len(idx)} of {len(K)} kernels are filter-like")
        W.append(K[idx]); tag += [(L, i) for i in idx]
    W = np.vstack(W)

    prm = fit_gabors(W); G = np.array([gabor(p) for p in prm])
    tcos = np.abs((W * G).sum(1)) / (np.linalg.norm(W, axis=1) * np.linalg.norm(G, axis=1))
    P, Q = power_dist(W), power_dist(G)
    dist = wasserstein1(P, Q)
    score = (pct_rank(tcos, True) + pct_rank(dist, False)) / 2
    top = np.argsort(-score)[:N]

    for r, k in enumerate(top, 1):
        L, i = tag[k]; mu, s, f = prm[k, :3]
        print(f"{r:3d}. conv{L} #{i:<3d} f {f:.2f}  σ {s:.1f}  μ {mu:.1f}  |cos| {tcos[k]:.2f}  W1 {dist[k]:.3f}  score {score[k]:.3f}")
    out = f"best{N}_gabor_kernels.png"
    plot_top(top, W, G, P, Q, tcos, dist, prm, tag, out)
    print(f"saved {out}")
    if "--gif" in sys.argv:
        out = f"best{N}_gabor_kernels.gif"
        make_gif(top, W, G, P, Q, tcos, dist, score, prm, tag, out)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
