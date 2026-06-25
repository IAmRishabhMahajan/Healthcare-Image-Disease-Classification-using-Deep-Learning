"""Image preprocessing utilities."""

import os
import glob
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import yaml


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_dataframe(data_root: str, classes: list, image_subdir: str = "images") -> pd.DataFrame:
    """Scan dataset directory and return a DataFrame with (filepath, label, class_name)."""
    records = []
    for label_idx, class_name in enumerate(classes):
        class_dir = os.path.join(data_root, class_name, image_subdir)
        if not os.path.isdir(class_dir):
            # Try without subdir (some dataset versions)
            class_dir = os.path.join(data_root, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(
                f"Class directory not found: {class_dir}\n"
                f"Expected: {data_root}/{class_name}/{image_subdir}/"
            )
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG"):
            for fp in glob.glob(os.path.join(class_dir, ext)):
                records.append({"filepath": fp, "label": label_idx, "class_name": class_name})

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No images found under {data_root}. Check your dataset path.")
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def split_dataframe(
    df: pd.DataFrame,
    val_split: float = 0.15,
    test_split: float = 0.15,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split."""
    train_df, test_df = train_test_split(
        df, test_size=test_split, stratify=df["label"], random_state=random_seed
    )
    adjusted_val = val_split / (1.0 - test_split)
    train_df, val_df = train_test_split(
        train_df, test_size=adjusted_val, stratify=train_df["label"], random_state=random_seed
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def compute_class_weights(labels: np.ndarray, num_classes: int) -> dict:
    """Compute balanced class weights for imbalanced datasets."""
    from sklearn.utils.class_weight import compute_class_weight

    weights = compute_class_weight(
        class_weight="balanced", classes=np.arange(num_classes), y=labels
    )
    return {i: float(w) for i, w in enumerate(weights)}


def get_dataset_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-class image counts."""
    stats = df.groupby("class_name").size().reset_index(name="count")
    stats["percentage"] = (stats["count"] / stats["count"].sum() * 100).round(2)
    return stats
