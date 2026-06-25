"""
Evaluate a saved model on the test split.

Usage:
    python evaluate.py --model models/DenseNet121_best.keras
    python evaluate.py --model models/DenseNet121_best.keras --split test
"""

import os
import argparse
import numpy as np
import tensorflow as tf

from src.data.preprocessing import load_config, build_dataframe, split_dataframe
from src.data.dataset import build_tf_dataset
from src.utils.metrics import evaluate_model, print_metrics_summary, save_metrics_csv
from src.utils.visualization import (
    plot_confusion_matrix, plot_roc_curves, plot_sample_images,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained model.")
    parser.add_argument("--model",    required=True, help="Path to saved .keras model")
    parser.add_argument("--config",   default="config/config.yaml")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--split",    default="test", choices=["train", "val", "test"])
    return parser.parse_args()


def main():
    args  = parse_args()
    cfg   = load_config(args.config)

    if args.data_dir:
        cfg["dataset"]["path"] = args.data_dir

    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)
    results_dir = cfg["paths"]["results_dir"]
    class_names = cfg["dataset"]["classes"]
    img_size    = tuple(cfg["preprocessing"]["image_size"])
    batch_size  = cfg["training"]["batch_size"]
    num_classes = cfg["model"]["num_classes"]

    # Build split
    df = build_dataframe(
        cfg["dataset"]["path"],
        cfg["dataset"]["classes"],
        cfg["dataset"].get("image_subdir", "images"),
    )
    train_df, val_df, test_df = split_dataframe(
        df,
        val_split=cfg["dataset"]["val_split"],
        test_split=cfg["dataset"]["test_split"],
        random_seed=cfg["dataset"]["random_seed"],
    )
    split_map = {"train": train_df, "val": val_df, "test": test_df}
    eval_df   = split_map[args.split]

    eval_ds = build_tf_dataset(
        eval_df, img_size, num_classes, batch_size,
        augment=False,
        standardize=cfg["preprocessing"]["standardize"],
        shuffle=False,
    )

    print(f"\nLoading model: {args.model}")
    model = tf.keras.models.load_model(args.model)
    model.summary()

    print(f"\nRunning inference on {args.split} split ({len(eval_df)} images)...")
    y_pred_probs = model.predict(eval_ds, verbose=1)
    y_true       = eval_df["label"].values

    metrics = evaluate_model(y_true, y_pred_probs, class_names)
    print_metrics_summary(metrics, class_names)

    model_stem = os.path.splitext(os.path.basename(args.model))[0]
    plot_confusion_matrix(
        metrics["confusion_matrix"], class_names,
        save_path=os.path.join(results_dir, f"{model_stem}_{args.split}_cm.png"),
    )
    plot_roc_curves(
        y_true, y_pred_probs, class_names,
        save_path=os.path.join(results_dir, f"{model_stem}_{args.split}_roc.png"),
    )
    save_metrics_csv(
        metrics, class_names,
        save_path=os.path.join(results_dir, f"{model_stem}_{args.split}_metrics.csv"),
    )


if __name__ == "__main__":
    main()
