"""
Download and smoke-test the Mantis time-series classification foundation model.

Source: https://github.com/vfeofanov/mantis (Apache-2.0, Huawei Noah's Ark Lab)

Usage:
    pip install mantis-tsfm
    python download_mantis.py                                  # MantisV2 (ICML'26 checkpoint)
    python download_mantis.py --checkpoint paris-noah/Mantis-8M
    python download_mantis.py --revision <commit_sha>          # pin an exact version
"""
import argparse
import sys

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download

# checkpoint -> backbone class in mantis.architecture
CHECKPOINTS = {
    "paris-noah/MantisV2": "MantisV2",
    "paris-noah/Mantis-8M": "MantisV1",
    "paris-noah/MantisPlus": "MantisV1",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", default="paris-noah/MantisV2", choices=CHECKPOINTS)
    parser.add_argument("--revision", default="main", help="Branch or commit SHA to pin")
    args = parser.parse_args()

    # 1. Download weights into the local Hugging Face cache
    try:
        info = HfApi().model_info(args.checkpoint, revision=args.revision)
        path = snapshot_download(args.checkpoint, revision=info.sha)
    except Exception as exc:
        print(f"Download failed for {args.checkpoint}@{args.revision}: {exc}", file=sys.stderr)
        return 1
    print(f"Downloaded {args.checkpoint} to {path}")
    print(f"Commit: {info.sha}  (use --revision {info.sha} to pin this exact version)")

    # 2. Load the network
    try:
        from mantis import architecture
        from mantis.trainer import MantisTrainer
    except ImportError:
        print("Package missing: run `pip install mantis-tsfm`", file=sys.stderr)
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    network_cls = getattr(architecture, CHECKPOINTS[args.checkpoint])
    network = network_cls(device=device).from_pretrained(args.checkpoint, revision=info.sha)

    # 3. Smoke test: 8 random univariate series of length 512 -> embeddings
    X = np.random.default_rng(0).standard_normal((8, 1, 512)).astype(np.float32)
    Z = MantisTrainer(device=device, network=network).transform(X)
    print(f"Device: {device} | input {X.shape} -> embeddings {np.asarray(Z).shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
