# MLWare'26 – Sherlock Files

This project trains a **pairwise ranking FrameScorer** augmented with a **TransformerEncoder** to recover the chronological order of shuffled video frames!

## Recent Enhancements
We overhauled the baseline CNN-only model so that it now uses a Transformer to look at the entire sequence of images at once and compare them against each other for temporal awareness.

## Dataset path

Your extracted dataset folder is currently at:
`C:\Users\laptop\Downloads\ml-ware-26-sherlock-files-cursor\Evidence_Motion_Records_MLWare_26 (2)\Evidence_Motion_Records_MLWare_26`

It must contain:
- `train/` (mp4s)
- `test/` (mp4s)
- `train_labels.json`

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🚀 Option 1: Fast Zero-Shot Submission (No Training Required!)
If you are short on time and need to submit *immediately*, we use a pre-trained ImageNet model combined with a Nearest-Neighbor sequence path solver to order the frames contextually without requiring any GPU training hours!

**Run this command:**
```bash
python zero_shot_infer.py
```
This produces `submission.csv` in your folder in under 10 minutes. Upload this to Kaggle!

---

## 🏋️ Option 2: Train the Full Custom Transformer
If you have a couple of hours and a GPU, you can train the custom multi-frame attention model for maximum score.

### Automated Pipeline
You can run the entire training and inference pipeline using:
```cmd
.\run_pipeline.bat
```

### Manual Training
If you prefer running training manually:
```bash
python train.py --data_root "C:\Users\laptop\Downloads\ml-ware-26-sherlock-files-cursor\Evidence_Motion_Records_MLWare_26 (2)\Evidence_Motion_Records_MLWare_26" --out_dir runs\baseline
```
*(This saves your weights to `runs/baseline/model.pt`)*

### Manual Inference
To generate your Kaggle submission after training:
```bash
python infer.py --data_root "C:\Users\laptop\Downloads\ml-ware-26-sherlock-files-cursor\Evidence_Motion_Records_MLWare_26 (2)\Evidence_Motion_Records_MLWare_26" --weights runs\baseline\model.pt --submission submission_full.csv
```
The output matches the Kaggle style: `ID,order` where `order` is a localized 1-based JSON array.
