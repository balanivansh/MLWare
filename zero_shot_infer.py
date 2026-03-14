# zero_shot_infer.py
# Beginner comment: Since training takes hours and we only have 10 minutes,
# this script uses a "zero-shot" approach. It extracts features from a pre-trained ImageNet model
# and links frames together by finding the most visually similar next frame (Nearest Neighbor path).
# This gives a decent chronological ordering without doing any custom training!

import os
import torch
import torchvision.transforms as T
import timm
from mlware_video import read_all_frames_rgb
from infer import list_test_videos
import pandas as pd
import numpy as np
from tqdm import tqdm

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Load a pre-trained ResNet. This already knows how to extract good features from images!
    model = timm.create_model("resnet18", pretrained=True, num_classes=0, global_pool="avg")
    model.to(device)
    model.eval()

    tf = T.Compose([
        T.ToTensor(),
        T.Resize((224, 224), antialias=True),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    test_dir = r"C:\Users\laptop\Downloads\ml-ware-26-sherlock-files-cursor\Evidence_Motion_Records_MLWare_26 (2)\Evidence_Motion_Records_MLWare_26\test"
    test_files = list_test_videos(test_dir)
    
    rows = []
    with torch.no_grad():
        for fn in tqdm(test_files, desc="zero-shot infer"):
            vid = os.path.splitext(fn)[0]
            vp = os.path.join(test_dir, fn)
            try:
                vf = read_all_frames_rgb(vp)
            except Exception as e:
                print(f"Error reading {vp}: {e}")
                continue
            
            # Extract features for all frames
            x = torch.stack([tf(fr) for fr in vf.frames_rgb], dim=0).to(device)
            feats = model(x).cpu().numpy() # (N, features)
            
            # Calculate distance between every pair of frames
            N = feats.shape[0]
            dist_mat = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=2)
            
            # Find the most "extreme" frame to start our sequence
            mean_feat = np.mean(feats, axis=0)
            dists_to_mean = np.linalg.norm(feats - mean_feat, axis=1)
            curr = np.argmax(dists_to_mean) 
            
            order = [curr]
            unvisited = set(range(N))
            unvisited.remove(curr)
            
            # Greedy nearest neighbor: always pick the most similar unvisited frame next
            while unvisited:
                next_node = min(unvisited, key=lambda i: dist_mat[curr, i])
                order.append(next_node)
                unvisited.remove(next_node)
                curr = next_node
                
            # Output in Kaggle's 1-based indexing format
            order_1based = [i + 1 for i in order]
            rows.append({"ID": vid, "order": f"[{', '.join(map(str, order_1based))}]"})
            
    sub = pd.DataFrame(rows, columns=["ID", "order"])
    sub.to_csv("submission.csv", index=False)
    print("Saved submission.csv successfully!")

if __name__ == "__main__":
    main()
