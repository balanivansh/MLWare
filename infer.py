from __future__ import annotations

import argparse
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from tqdm import tqdm

from mlware_video import read_all_frames_rgb
from model import FrameScorer


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--weights", type=str, required=True)
    # Output CSV compatible with Kaggle competition:
    # header: ID,order
    # order: space-separated frame indices (no brackets)
    ap.add_argument("--submission", type=str, default="submission_full.csv")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max_frames", type=int, default=None)
    return ap.parse_args()


def list_test_videos(test_dir: str) -> List[str]:
    vids = [f for f in os.listdir(test_dir) if f.lower().endswith(".mp4")]
    # sort by numeric id if possible
    def key(x: str):
        base = os.path.splitext(x)[0]
        try:
            return int(base.split("_")[1])
        except Exception:
            return base

    vids.sort(key=key)
    return vids


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.weights, map_location="cpu")
    backbone = ckpt.get("backbone", "resnet18")
    image_size = int(ckpt.get("image_size", 224))

    model = FrameScorer(backbone=backbone, pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(args.device)
    model.eval()

    tf = T.Compose(
        [
            T.ToTensor(),
            T.Resize((image_size, image_size), antialias=True),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    test_dir = os.path.join(args.data_root, "test")
    test_files = list_test_videos(test_dir)

    rows: List[Dict[str, str]] = []
    with torch.no_grad():
        for fn in tqdm(test_files, desc="infer"):
            vid = os.path.splitext(fn)[0]
            vp = os.path.join(test_dir, fn)
            vf = read_all_frames_rgb(vp, max_frames=args.max_frames)
            n = vf.n

            x = torch.stack([tf(fr) for fr in vf.frames_rgb], dim=0).to(args.device)  # (N,3,H,W)
            
            # Beginner comment: During inference, we add a batch dimension of 1.
            # So the shape becomes (1, N, 3, H, W) where N is total frames in the video.
            # The Transformer processes all frames in this single batch to understand context.
            scores = model(x.unsqueeze(0)).squeeze(0).detach().float().cpu().numpy()  # (N,)

            # Earlier frames should have lower score.
            order = np.argsort(scores).astype(int).tolist()  # 0-based

            # Kaggle's sample_submission uses 1-based indices in the list.
            order_1based = [i + 1 for i in order]
            rows.append({"ID": vid, "order": f"[{', '.join(map(str, order_1based))}]"})

    sub = pd.DataFrame(rows, columns=["ID", "order"])
    sub.to_csv(args.submission, index=False)
    print(f"Wrote: {args.submission}")


if __name__ == "__main__":
    main()

