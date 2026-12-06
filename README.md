# Cement Crack Detection Using Vision Transformer (ViT)

A computer-vision project that classifies cement/concrete surface images into crack and non-crack categories using a Vision Transformer (ViT). The repository includes a Google Colab notebook and companion Python scripts for model training and image/video inference.

> **Project status:** The notebook has been uploaded to GitHub. The training and inference scripts are included as companion code, but the complete end-to-end workflow still needs to be verified with the original dataset and checkpoint. Do not treat any saved notebook metric as independently verified until the model-loading issue and evaluation have been checked.

## Contents

- [`Cement_Crack_Detection_FINAL.ipynb`](./Cement_Crack_Detection_FINAL.ipynb) — Google Colab notebook for the project.
- `train.py` — fine-tunes a pretrained Vision Transformer and evaluates it.
- `detect.py` — runs image, video, or webcam inference with an OpenCV display overlay.
- `requirements.txt` — Python dependencies.
- `dataset_final_v2/` — expected local dataset directory (not included in this repository).
- `outputs/` — expected directory for saved checkpoints and evaluation plots (generated locally).

## Model and approach

The companion training script uses:

- **Architecture:** `google/vit-base-patch16-224` (ViT-Base/16).
- **Framework:** PyTorch and Hugging Face Transformers.
- **Input size:** 224 × 224 pixels.
- **Task:** Two-class image classification.
- **Fine-tuning:** The script freezes the ViT backbone initially, then unfreezes the final two transformer encoder blocks and the classification head.
- **Training configuration in `train.py`:** 5 epochs, batch size 64, AdamW optimizer, cosine-annealing learning-rate schedule, and cross-entropy loss with label smoothing.
- **Augmentation in `train.py`:** horizontal flip, vertical flip, color jitter, and random rotation for training images.

The notebook and companion scripts should be checked together before assuming they use identical preprocessing, class mappings, or checkpoint formats.

## Dataset layout

The training script expects an `ImageFolder`-compatible directory structure:

```text
dataset_final_v2/
├── train/
│   ├── <class_1>/
│   │   ├── image_001.jpg
│   │   └── ...
│   └── <class_2>/
│       ├── image_001.jpg
│       └── ...
└── test/
    ├── <class_1>/
    │   ├── image_001.jpg
    │   └── ...
    └── <class_2>/
        ├── image_001.jpg
        └── ...
```

Use the same class-folder names and ordering in both `train/` and `test/`. The class names determine the numeric labels used by `torchvision.datasets.ImageFolder`.

The dataset is not committed to this repository. Add it locally or mount it in Google Colab/Google Drive, then update `train_dir` and `test_dir` in the `CFG` section of `train.py` if your folders are stored elsewhere.

## Run in Google Colab

1. Open the [project notebook](https://colab.research.google.com/github/Sukhada29/cement-crack-detection/blob/main/Cement_Crack_Detection_FINAL.ipynb).
2. In Colab, select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
3. Connect Google Drive if your dataset/checkpoint is stored there.
4. Follow the notebook cells in order and make sure the dataset paths point to the correct folders.
5. Run the notebook from the first setup/import cell through evaluation and inference.

GPU availability depends on the Colab account and current resource limits. A GPU is recommended, but availability is not guaranteed.

## Run the companion training script locally or in Colab

### 1. Clone the repository

```bash
git clone https://github.com/Sukhada29/cement-crack-detection.git
cd cement-crack-detection
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with the CUDA version available in your environment. Follow the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) if the default installation does not detect your GPU.

### 4. Place the dataset

Make sure the dataset follows the folder layout shown above. The default paths in `train.py` are:

```python
"train_dir": "dataset_final_v2/train"
"test_dir": "dataset_final_v2/test"
```

### 5. Train and evaluate

```bash
python train.py
```

The companion script is configured to save epoch checkpoints, a final checkpoint, and a training/evaluation dashboard under `outputs/`.

Expected output paths include:

```text
outputs/
├── vit_epoch_1.pth
├── ...
├── vit_crack_final.pth
└── dashboard.png
```

Actual files and metrics depend on a successful run.

## Run image, video, or webcam detection

The companion `detect.py` script expects the trained checkpoint at:

```text
outputs/vit_crack_final.pth
```

Run webcam inference:

```bash
python detect.py --source 0
```

Run inference on an image:

```bash
python detect.py --source path/to/image.jpg
```

Run inference on a video:

```bash
python detect.py --source path/to/video.mp4
```

The OpenCV window displays the predicted class and confidence. During video/webcam inference, press **Q** to quit and **S** to save a screenshot.

> **Important compatibility check:** Before relying on predictions, confirm that the checkpoint was produced by the same model architecture and preprocessing expected by `detect.py`. Also confirm that the class order in the checkpoint matches the crack/non-crack interpretation in the display code. A class label such as `positive` or `negative` cannot safely be interpreted as “crack” without an explicit class mapping.

## Results

Add final test-set metrics here only after rerunning evaluation with the correct checkpoint and held-out test data.

| Metric | Verified result |
|---|---|
| Test accuracy | To be verified |
| Precision | To be verified |
| Recall | To be verified |
| F1-score | To be verified |

Include the generated confusion matrix and sample predictions in the repository (for example, under `results/`) once they have been produced and checked.

## Known verification items

Before describing this project as fully reproducible, verify the following:

- [ ] The notebook's model checkpoint loads without classifier-weight mismatch warnings.
- [ ] Training and test datasets use identical class names and class-to-index mappings.
- [ ] Training and inference use the same image normalization/preprocessing.
- [ ] The predicted class index is mapped explicitly to crack or non-crack.
- [ ] Evaluation is run on a held-out test set with no train/test overlap.
- [ ] Image, video, and (where available) webcam inference are tested successfully.
- [ ] Reported metrics are generated from the verified checkpoint and test set.

## Technologies

- Python
- PyTorch
- Torchvision
- Hugging Face Transformers
- Vision Transformer (ViT)
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- Google Colab

## Future improvements

- Add a clear, configurable mapping from dataset labels to crack/non-crack.
- Save preprocessing configuration alongside the trained model.
- Add automated tests for checkpoint loading and single-image prediction.
- Add verified sample predictions and evaluation visualizations.
- Consider class-wise metrics and additional evaluation on images from different concrete surfaces and lighting conditions.

## Author

**Sukhada Harsulkar**

GitHub: [@Sukhada29](https://github.com/Sukhada29)

---

If you use or build on this project, please cite this repository.
