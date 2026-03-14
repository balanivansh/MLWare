from __future__ import annotations

import argparse
import os
import random
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import build_train_index, PairwiseVideoDataset
from model import FrameScorer, pairwise_logistic_loss


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="runs/baseline")
    ap.add_argument("--backbone", type=str, default="resnet18")
    ap.add_argument("--epochs", type=int, default=15, help="Increased epochs for better training with Transformer")
    ap.add_argument("--limit_videos", type=int, default=0, help="Train on all videos for max performance (0 = all).")
    ap.add_argument("--lr", type=float, default=1e-4, help="Lower learning rate works better with Transformers")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--frames_per_video", type=int, default=24)
    ap.add_argument("--pairs_per_video", type=int, default=256)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def collate(batch: List[dict]) -> dict:

    x = torch.stack([b["x"] for b in batch], dim=0)  # (B,K,3,H,W)
    pair_i = [b["pair_i"] for b in batch]
    pair_j = [b["pair_j"] for b in batch]
    y = [b["y"] for b in batch]
    return {"x": x, "pair_i": pair_i, "pair_j": pair_j, "y": y}


def main() -> None:
    args = parse_args()
    seed_all(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    examples = build_train_index(args.data_root)
    if args.limit_videos and args.limit_videos > 0:
        examples = examples[: args.limit_videos]
    ds = PairwiseVideoDataset(
        examples,
        frames_per_video=args.frames_per_video,
        pairs_per_video=args.pairs_per_video,
        image_size=args.image_size,
        seed=args.seed,
    )

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.device.startswith("cuda"),
        collate_fn=collate,
    )

    model = FrameScorer(backbone=args.backbone, pretrained=True).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    model.train()
    for ep in range(1, args.epochs + 1):
        pbar = tqdm(dl, desc=f"epoch {ep}/{args.epochs}")
        running = 0.0
        n_steps = 0
        for batch in pbar:
            # Beginner comment: x shape is (Batch, Frames, Channels, Height, Width)
            x = batch["x"].to(args.device)
            bsz, k = x.shape[0], x.shape[1]
            
            # Beginner comment: Pass the tensor directly so the FrameScorer has context of all frames
            scores = model(x)  # (Batch, Frames)

            loss = 0.0
            for b in range(bsz):
                li = batch["pair_i"][b].to(args.device)
                lj = batch["pair_j"][b].to(args.device)
                y = batch["y"][b].to(args.device)
                loss = loss + pairwise_logistic_loss(scores[b], li, lj, y)
            loss = loss / bsz

            opt.zero_grad(set_to_none=True)
            loss.backward()
            
            # Beginner comment: Clip gradients to make Transformer training more stable
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            opt.step()

            running += float(loss.detach().cpu())
            n_steps += 1
            pbar.set_postfix(loss=running / max(1, n_steps))

        ckpt_path = os.path.join(args.out_dir, "model.pt")
        torch.save(
            {
                "model_state": model.state_dict(),
                "backbone": args.backbone,
                "image_size": args.image_size,
            },
            ckpt_path,
        )

    print(f"Saved weights to: {os.path.join(args.out_dir, 'model.pt')}")


if __name__ == "__main__":
    main()

