@echo off
echo "Starting Full Training Pipeline for MLWare'26 Sherlock Files"
echo "=========================================================="
echo "This will train the TransformerEncoder FrameScorer on the full dataset for 15 epochs."
echo "Note: This may take several hours depending on your GPU."

.\.venv\Scripts\python.exe train.py --data_root "C:\Users\laptop\Downloads\ml-ware-26-sherlock-files-cursor\Evidence_Motion_Records_MLWare_26 (2)\Evidence_Motion_Records_MLWare_26"

echo "Training completed! Model saved to runs/baseline/model.pt"
echo "Starting Inference..."

.\.venv\Scripts\python.exe infer.py --data_root "C:\Users\laptop\Downloads\ml-ware-26-sherlock-files-cursor\Evidence_Motion_Records_MLWare_26 (2)\Evidence_Motion_Records_MLWare_26" --weights runs/baseline/model.pt --submission submission_full.csv

echo "Inference completed! Final submission saved as submission_full.csv"
pause
