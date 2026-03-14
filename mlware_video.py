from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoFrames:
    frames_rgb: List[np.ndarray]  # each HxWx3 uint8 RGB

    @property
    def n(self) -> int:
        return len(self.frames_rgb)


def _bgr_to_rgb(frame_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def read_all_frames_rgb(video_path: str, max_frames: Optional[int] = None) -> VideoFrames:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frames: List[np.ndarray] = []
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frames.append(_bgr_to_rgb(frame_bgr))
            if max_frames is not None and len(frames) >= max_frames:
                break
    finally:
        cap.release()

    if len(frames) == 0:
        raise RuntimeError(f"No frames read from: {video_path}")
    return VideoFrames(frames_rgb=frames)


def sample_indices(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    if k >= n:
        return np.arange(n, dtype=np.int64)
    return np.sort(rng.choice(n, size=k, replace=False).astype(np.int64))


def invert_label(order_list: List[int]) -> List[int]:
    """
    Given chronological -> corrupted_index mapping, return corrupted_index -> chronological_rank.
    Example label: [5,6,7,8,9,4,3,2,1,0]
    Inverted: inv[5]=0, inv[6]=1, ..., inv[0]=9
    """
    if len(order_list) == 0:
        return []
    n = max(order_list) + 1
    inv = [0] * n
    for chrono_rank, corrupted_idx in enumerate(order_list):
        inv[corrupted_idx] = chrono_rank
    return inv


def kendall_tau_from_orders(gt: List[int], pred: List[int]) -> float:
    """
    Kendall tau between two permutations represented as "chronological -> corrupted_index".
    Implemented via inversion count between induced ranks.
    """
    if len(gt) != len(pred) or len(gt) == 0:
        raise ValueError("Orders must have same non-zero length")

    # Convert to "corrupted_index -> rank"
    gt_rank = invert_label(gt)
    pred_rank = invert_label(pred)

    n = len(gt_rank)
    c = 0
    d = 0
    for i in range(n):
        for j in range(i + 1, n):
            a = gt_rank[i] - gt_rank[j]
            b = pred_rank[i] - pred_rank[j]
            if a == 0 or b == 0:
                continue
            if (a > 0) == (b > 0):
                c += 1
            else:
                d += 1
    denom = c + d
    if denom == 0:
        return 0.0
    return (c - d) / denom

