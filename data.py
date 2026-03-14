from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

from mlware_video import invert_label, read_all_frames_rgb, sample_indices


@dataclass(frozen=True)
class VideoExample:
    video_id: str
    video_path: str
    # chronological -> corrupted_index (as provided)
    order_list: List[int]


def load_labels(labels_path: str) -> Dict[str, List[int]]:
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = json.load(f)
    # labels maps "video_0" -> [chronological -> corrupted_index]
    return labels


def build_train_index(data_root: str) -> List[VideoExample]:
    labels_path = os.path.join(data_root, "train_labels.json")
    labels = load_labels(labels_path)
    out: List[VideoExample] = []
    for vid, order in labels.items():
        vp = os.path.join(data_root, "train", f"{vid}.mp4")
        if not os.path.exists(vp):
            # Some datasets use numeric filenames; fall back to direct match.
            vp = os.path.join(data_root, "train", f"{vid}.mp4")
        out.append(VideoExample(video_id=vid, video_path=vp, order_list=order))
    return out


class PairwiseVideoDataset(Dataset):
    """
    Samples a single video per item and returns:
      - tensor frames (K, 3, H, W)
      - pair indices (P,2) into the K frames
      - pair labels y (P,) where 1 means left earlier than right
      - original corrupted indices for each of the K sampled frames
    """

    def __init__(
        self,
        examples: List[VideoExample],
        frames_per_video: int = 24,
        pairs_per_video: int = 256,
        image_size: int = 224,
        seed: int = 42,
    ):
        self.examples = examples
        self.frames_per_video = frames_per_video
        self.pairs_per_video = pairs_per_video
        self.rng = np.random.default_rng(seed)

        self.tf = T.Compose(
            [
                T.ToTensor(),  # uint8 RGB -> float32 0..1, (C,H,W)
                T.Resize((image_size, image_size), antialias=True),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int):
        ex = self.examples[idx]
        vf = read_all_frames_rgb(ex.video_path)
        n = vf.n

        k = min(self.frames_per_video, n)
        sampled = sample_indices(n, k, self.rng)

        frames = [self.tf(vf.frames_rgb[i]) for i in sampled]
        x = torch.stack(frames, dim=0)  # (K,3,H,W)

        # Build pair labels from chronological ranks.
        # Some labels can contain indices beyond len(order_list); use the video frame count `n`.
        inv = invert_label(ex.order_list) if len(ex.order_list) >= n else None
        if inv is None or len(inv) < n:
            inv_full = [0] * n
            # default fallback: identity ranks (won't crash, but training will be weak)
            for ii in range(n):
                inv_full[ii] = ii
            for chrono_rank, corrupted_idx in enumerate(ex.order_list):
                if 0 <= corrupted_idx < n:
                    inv_full[corrupted_idx] = chrono_rank
            inv = inv_full
        ranks = torch.tensor([inv[int(i)] for i in sampled], dtype=torch.long)
        # Sample random pairs among K.
        p = min(self.pairs_per_video, k * (k - 1) // 2)
        ii = self.rng.integers(0, k, size=p, dtype=np.int64)
        jj = self.rng.integers(0, k, size=p, dtype=np.int64)
        neq = ii != jj
        ii = ii[neq]
        jj = jj[neq]
        if len(ii) == 0:
            ii = np.array([0], dtype=np.int64)
            jj = np.array([min(1, k - 1)], dtype=np.int64)
        i_t = torch.from_numpy(ii)
        j_t = torch.from_numpy(jj)
        y = (ranks[i_t] < ranks[j_t]).float()  # 1 => i earlier

        return {
            "video_id": ex.video_id,
            "x": x,
            "pair_i": i_t,
            "pair_j": j_t,
            "y": y,
            "sampled_corrupted_idx": torch.from_numpy(sampled.astype(np.int64)),
            "sampled_ranks": ranks,
        }

