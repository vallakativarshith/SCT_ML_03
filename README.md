# SVM Cats vs Dogs training

This repository includes a small training script that trains an SVM classifier on the provided cats/dogs dataset.

Files added:
- `train_svm.py` — loads images, extracts HOG features, trains a `LinearSVC` pipeline, evaluates on validation/test sets and saves the model.
- `requirements.txt` — Python dependencies.

Quick start (PowerShell):

```powershell
python -m pip install -r .\requirements.txt
python .\train_svm.py --data-dir "c:\Users\vijay\OneDrive\Desktop\Hemanth_file\varshith\dogcats\archive (1)\dataset" --max-per-class 200 --model-out models/svm_hog.joblib
```

Notes:
- Use `--max-per-class` to limit images per class for quick tests.
- The script expects the dataset layout exactly as `train/`, `validation/`, `test/` each containing `cats/` and `dogs/` subfolders.
- If you prefer CNN embeddings instead of HOG, I can add an option to use a pretrained network (TensorFlow/Keras or PyTorch).
