# Healthcare Image Disease Classification using Deep Learning

Classifies chest X-ray images into four disease categories using transfer learning on the **COVID-19 Radiography Database**.

| Class | Description |
|---|---|
| COVID-19 | SARS-CoV-2 positive chest X-rays |
| Normal | Healthy chest X-rays |
| Viral Pneumonia | Non-COVID viral pneumonia |
| Lung Opacity | Non-COVID lung opacity |

**Model:** DenseNet121 (pretrained ImageNet) with a custom classification head, trained in two phases (frozen backbone → full fine-tuning).

---

## Project Structure

```
├── config/
│   └── config.yaml              # All hyperparameters and paths
├── data/
│   └── README.md                # Dataset download instructions
├── models/                      # Saved model weights (.keras)
├── notebooks/
│   ├── 01_EDA.ipynb             # Exploratory data analysis
│   └── 02_Model_Training_and_Evaluation.ipynb
├── results/                     # Plots, metrics CSVs
├── src/
│   ├── data/
│   │   ├── dataset.py           # tf.data pipeline + augmentation
│   │   └── preprocessing.py     # DataFrame builder, splits, class weights
│   ├── models/
│   │   └── model.py             # Model factory (DenseNet121, ResNet50, …)
│   └── utils/
│       ├── metrics.py           # Accuracy, F1, AUC, classification report
│       └── visualization.py     # Training curves, confusion matrix, ROC, Grad-CAM
├── train.py                     # Full training pipeline (CLI)
├── evaluate.py                  # Evaluate a saved model on any split
└── predict.py                   # Inference on single image or folder + Grad-CAM
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the dataset

Follow [data/README.md](data/README.md). After extraction:

```
data/COVID-19_Radiography_Database/
├── COVID/images/
├── Normal/images/
├── Viral Pneumonia/images/
└── Lung_Opacity/images/
```

### 3. Train

```bash
# Default: DenseNet121, 50 epochs, batch size 32
python train.py

# Custom backbone
python train.py --backbone ResNet50 --epochs 40 --batch-size 16
```

### 4. Evaluate

```bash
python evaluate.py --model models/DenseNet121_best.keras --split test
```

### 5. Predict (single image)

```bash
python predict.py --model models/DenseNet121_best.keras --image path/to/xray.png
python predict.py --model models/DenseNet121_best.keras --image path/to/xray.png --gradcam
```

### 6. Notebooks

Open Jupyter and run in order:

```bash
jupyter notebook notebooks/
```

| Notebook | Purpose |
|---|---|
| `01_EDA.ipynb` | Class distribution, sample images, intensity analysis, augmentation preview |
| `02_Model_Training_and_Evaluation.ipynb` | End-to-end training, confusion matrix, ROC curves, Grad-CAM |

---

## Configuration

All settings are in [config/config.yaml](config/config.yaml). Key options:

| Parameter | Default | Description |
|---|---|---|
| `model.backbone` | `DenseNet121` | `DenseNet121`, `ResNet50`, `EfficientNetB0`, `EfficientNetB3`, `VGG16` |
| `model.freeze_backbone_epochs` | `10` | Epochs to train head before unfreezing |
| `training.epochs` | `50` | Total epochs (phases 1+2) |
| `training.batch_size` | `32` | |
| `training.initial_learning_rate` | `1e-3` | Phase 1 (head only) |
| `training.fine_tune_learning_rate` | `1e-4` | Phase 2 (full model) |
| `training.use_class_weights` | `true` | Balance the imbalanced classes |

---

## Expected Results

With DenseNet121 on the full dataset (typical range):

| Metric | Value |
|---|---|
| Test Accuracy | ~94–96% |
| Macro F1 | ~92–95% |
| Macro AUC | ~98–99% |

---

## Requirements

- Python 3.9+
- TensorFlow 2.12+
- GPU recommended (NVIDIA with CUDA 11.x+)

---

## Dataset Citation

M.E.H. Chowdhury et al., *"Can AI Help in Screening Viral and COVID-19 Pneumonia?"*, IEEE Access, 2020.  
T. Rahman et al., *"Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection Using Chest X-ray Images"*, Computers in Biology and Medicine, 2021.
