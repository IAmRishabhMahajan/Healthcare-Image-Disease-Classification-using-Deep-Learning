# Dataset Setup

## COVID-19 Radiography Database

**Source:** Kaggle — [tawsifurrahman/covid19-radiography-database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)

| Class | Images |
|---|---|
| Normal | 10,192 |
| Lung Opacity | 6,012 |
| COVID-19 | 3,616 |
| Viral Pneumonia | 1,345 |
| **Total** | **21,165** |

Images are chest X-rays in PNG format (299×299 px), stored under `<Class>/images/`.

---

## Download Instructions

### Option A — Kaggle CLI (recommended)

```bash
# Install Kaggle CLI
pip install kaggle

# Place your kaggle.json API token in ~/.kaggle/kaggle.json
# Get it from: https://www.kaggle.com/settings → API → Create New Token

# Download and extract into this folder
kaggle datasets download -d tawsifurrahman/covid19-radiography-database -p data/
cd data && unzip covid19-radiography-database.zip -d . && cd ..
```

After extraction the layout should be:

```
data/
└── COVID-19_Radiography_Database/
    ├── COVID/
    │   └── images/     ← PNG chest X-rays
    ├── Normal/
    │   └── images/
    ├── Viral Pneumonia/
    │   └── images/
    └── Lung_Opacity/
        └── images/
```

### Option B — Manual download

1. Go to https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database
2. Click **Download** (requires a free Kaggle account)
3. Extract the ZIP file so the folder structure matches the layout above

---

## Verify

```python
from src.data.preprocessing import load_config, build_dataframe, get_dataset_stats

cfg = load_config('config/config.yaml')
df  = build_dataframe(cfg['dataset']['path'], cfg['dataset']['classes'])
print(get_dataset_stats(df))
```
