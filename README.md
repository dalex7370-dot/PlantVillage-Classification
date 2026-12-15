# PlantVillage Plant Disease Classification (CECS 456, Final Project)

Classification of tomato leaf images into **9 disease classes + healthy** from the
PlantVillage dataset with convolutional neural networks.

- **Main model:** ResNet-18 pretrained on ImageNet, fully fine-tuned.
- **Comparison baseline:** a small 4-block CNN trained from scratch.
- **Metrics:** accuracy, macro-F1, confusion matrix, per-class precision/recall/F1,
  plus robustness tests under simulated field conditions (blur, noise, darkness, JPEG).

Author: Alexander Diaz

## Results

Test set: 2,727 images that were not used for training or model selection.
Full tables are in `results/comparison.md`; all figures are in `results/<model>/`.

| Model | Parameters | Epochs (best) | Train time | Test accuracy | Test macro-F1 | Errors |
|---|---|---|---|---|---|---|
| ResNet-18 (fine-tuned) | 11.2M | 10 (10) | 37.8 min | **0.9949** | **0.9935** | 14 |
| Simple CNN (scratch) | 1.2M | 20 (17) | 138.7 min | 0.9809 | 0.9754 | 52 |

**Robustness to simulated field conditions (test macro-F1):**

| Condition | ResNet-18 | Simple CNN |
|---|---|---|
| Clean | 0.9935 | 0.9754 |
| Darker (brightness x0.6) | 0.9952 | 0.9385 |
| JPEG quality 20 | 0.9446 | 0.7584 |
| Gaussian blur (sigma 2) | 0.6657 | 0.2785 |
| Gaussian noise (std 0.08) | 0.2148 | 0.5068 |

Both models are close to perfect on the clean, lab-style test images, but performance
drops sharply under blur and noise, which suggests that accuracy on photos taken in the
field would be considerably lower than the numbers above.

## Repository structure

```
configs/config.yaml      all settings: classes, split fractions, seed, hyperparameters
scripts/download_data.sh downloads the dataset from Kaggle
src/utils.py             config loading, seeding, device selection
src/prepare_data.py      class selection, duplicate detection, train/val/test split
src/dataset.py           Dataset class, preprocessing, augmentation, test-time corruptions
src/model.py             ResNet-18 and the scratch CNN
src/train.py             training loop (best checkpoint chosen by validation macro-F1)
src/evaluate.py          test metrics, confusion matrix, example predictions, robustness
src/compare.py           side-by-side comparison of the two models
splits/                  the exact train/val/test file lists used (committed)
results/                 metrics and figures (committed)
```

## 1. Setup

Tested with Python 3.13 on macOS 27.2.1 (Apple M3, PyTorch MPS backend). Also runs on
NVIDIA GPUs (CUDA) or CPU; the device is selected automatically.

> **Note:** on macOS 14 (Sonoma), this PyTorch version crashes when training on the Apple
> GPU (`MPSNDArray arrayViewWithShape:strides: unrecognized selector`). Update macOS, or
> run on CPU/CUDA.
>
> If downloading the pretrained ResNet-18 weights fails with `CERTIFICATE_VERIFY_FAILED`
> on macOS, run `"/Applications/Python 3.13/Install Certificates.command"` once.

```bash
git clone https://github.com/dalex7370-dot/PlantVillage-Classification.git
cd PlantVillage-Classification
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Get the data

The dataset is not stored in this repository (about 2 GB). Source:
[PlantVillage Dataset on Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)
(`abdallahalidev/plantvillage-dataset`). Only the `color` images of the 10 tomato
classes are used.

**Option A: script (needs a Kaggle API token)**

1. On kaggle.com go to Settings, API, "Create Legacy API Key" to download `kaggle.json`.
2. `mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json`
3. `bash scripts/download_data.sh`

**Option B: manual**

Click "Download" on the Kaggle page, then unzip so the folder layout is:

```
data/plantvillage dataset/color/Tomato___Bacterial_spot/...
```

```bash
mkdir -p data
unzip -q ~/Downloads/archive.zip -d data/
```

## 3. Run the full pipeline

**Trained models are included** in `checkpoints/`, so training can be skipped: after steps 1
and 2, run only the two `evaluate.py` commands and `compare.py` below.

Run every command from the repository root with the virtual environment active.

```bash
python src/prepare_data.py                 # about 2 min; regenerates splits/ (identical to the committed files)
python src/train.py --model resnet18       # about 40 min on an Apple M3
python src/train.py --model simple_cnn     # about 2.5 h on an Apple M3
python src/evaluate.py --model resnet18
python src/evaluate.py --model simple_cnn
python src/compare.py
```

For a quick functionality check, add `--epochs 1` to the training commands. **Warning:** this
overwrites the checkpoint and the training results in `results/`. Restore the committed files
afterwards with `git restore results checkpoints`.

## Method summary

**Classes and counts.** 10 tomato classes, 18,160 images. Per-class and per-split counts
are in `splits/class_counts.csv`. The classes are imbalanced (Yellow Leaf Curl Virus:
5,357 images; Tomato mosaic virus: 373), so macro-F1 is the main metric and the
training loss is weighted by inverse class frequency.

**Split (70/15/15, stratified, seed 42).** To keep duplicates and different versions of
the same image out of different splits, `prepare_data.py` computes an MD5 hash (exact
copies) and a 64-bit perceptual hash (near-identical versions) for every image. Images
with the same MD5, or with perceptual hashes at most 4 bits apart, are merged into one
group, and the split is made over groups. The script checks that no group appears in
two splits. Result: 14 exact duplicates and 65 duplicate groups (131 images) were found;
4 of these groups contain the same image under different disease labels (label noise in
the dataset). Details are in `splits/duplicates_summary.json`. Final split: 12,708 train /
2,725 validation / 2,727 test.

**Preprocessing.** Resize to 224x224 and normalize with ImageNet mean/std.
**Augmentation (training only).** Random resized crop (scale 0.8-1.0), horizontal and
vertical flips, rotation up to 20 degrees, and color jitter.

**Training.** AdamW, cosine learning-rate schedule, batch size 32, class-weighted
cross-entropy. ResNet-18: 10 epochs, lr 1e-4. Scratch CNN: 20 epochs, lr 1e-3. The
checkpoint with the best validation macro-F1 is kept; training stops early after 5
epochs without improvement. All values are in `configs/config.yaml`.

**Evaluation.** Accuracy, macro-F1, weighted-F1, per-class precision/recall/F1, confusion
matrix, most-confused class pairs, and the most confident correct and incorrect test
predictions. To estimate how performance could change on field photos, the test set is
also evaluated with Gaussian blur, Gaussian noise, reduced brightness, and heavy JPEG
compression.

## Reproducibility

- The exact split is committed in `splits/`, and all hyperparameters are in `configs/config.yaml`.
- Random seeds are fixed (Python, NumPy, PyTorch). GPU kernels (especially Apple MPS)
  are not fully deterministic, so retrained numbers can differ slightly in the last decimals.
- Package versions are pinned in `requirements.txt`.

## Citations

- **Dataset:** D. P. Hughes and M. Salathé, "An open access repository of images on plant
  health to enable the development of mobile disease diagnostics," arXiv:1511.08060, 2015.
  Kaggle mirror by Abdallah Ali: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
- **Model:** K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image
  Recognition," CVPR 2016. Pretrained ImageNet weights from torchvision
  (`ResNet18_Weights.IMAGENET1K_V1`).
- **Libraries:** PyTorch, torchvision, scikit-learn, pandas, NumPy, Matplotlib, seaborn,
  Pillow, ImageHash.