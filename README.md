# mantis-does-gabor

**Does a modern transformer-based foundation model know how to do frequency analysis?**

This repo downloads [MantisV2](https://huggingface.co/paris-noah/MantisV2) ([code](https://github.com/vfeofanov/mantis)), a time-series classification foundation model, and inspects the kernels of its two `Conv1d` layers (256 kernels of 41 taps each). It finds the filter-like kernels, fits a Gabor function to each, and ranks them by how Gabor-like they are.

This is a hobby project, started as part of an application to the [IMI AI/ML Fellowship](https://apply.workable.com/imachines/j/8FF70BA7C5/), research topic [*Making learned programs explicit*](https://www.imachines.com/imi-ai-ml-fellowships-2025-2026-high-risk-research#research-topic-making-learned-programs-explicit).

![Top 40 most Gabor-like kernels of MantisV2](assets/best40_gabor_kernels.gif)

Each frame shows one kernel (left, with its fitted Gabor dashed) and both power spectra (right), from the most to the least Gabor-like of the top 40.
All 40 on one page: [assets/best40_gabor_kernels.png](assets/best40_gabor_kernels.png).

## The idea

1. **Find the real filters.** In each layer, most kernels are small near-copies of the same noisy shape. A clear gap in the kernel norms separates them from the filter-like ones (47 in the first layer, 42 in the second).
2. **Fit a Gabor** to each filter: a Gaussian-windowed sinusoid with free center, width, frequency, amplitude and phase.
3. **Score the fit in two domains.** In time, the cosine similarity between kernel and Gabor. In frequency, the Wasserstein-1 distance between their power spectra. Kernels are ranked by the mean of the two percentile ranks, so a kernel ranks high only if it matches well in both.

What comes out: the first conv layer's best Gabor-like filters are sharp high-pass impulses at a fixed position, while the second layer's are low- and mid-band wavelets and multi-cycle oscillations. A few slow, ramp-like kernels are matched almost perfectly by very wide, low-frequency Gabors.

## Setup

Create a virtual environment and install the pinned dependencies (tested with Python 3.9 on macOS, CPU only):

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch is a large download (several hundred MB).

## Usage

```bash
python download_mantis.py              # downloads the weights and runs a smoke test
python gabor_top_kernels.py 40 --gif   # writes best40_gabor_kernels.png and .gif
```

`gabor_top_kernels.py [N] [--gif]` plots the top N kernels (default 40) as a gallery; `--gif` also writes the animation (one frame per kernel).

## Credits

MantisV2 is by Huawei Noah's Ark Lab, released under the Apache-2.0 license: <https://github.com/vfeofanov/mantis>. This repo only downloads and analyzes the published weights.
