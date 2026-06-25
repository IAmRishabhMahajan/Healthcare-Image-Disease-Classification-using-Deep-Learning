"""
Main training script.

Usage:
    python train.py
    python train.py --backbone ResNet50 --epochs 30 --batch-size 16
    python train.py --config config/config.yaml --data-dir data/COVID-19_Radiography_Database
"""

import os
import argparse
import yaml
import numpy as np
import tensorflow as tf

from src.data.preprocessing import (
    load_config, build_dataframe, split_dataframe,
    compute_class_weights, get_dataset_stats,
)
from src.data.dataset import build_tf_dataset
from src.models.model import build_model, compile_model, unfreeze_backbone, get_callbacks
from src.utils.visualization import plot_training_history, plot_confusion_matrix, plot_roc_curves
from src.utils.metrics import evaluate_model, print_metrics_summary, save_metrics_csv


def parse_args():
    parser = argparse.ArgumentParser(description="Train a disease-classification model.")
    parser.add_argument("--config",      default="config/config.yaml")
    parser.add_argument("--data-dir",    default=None, help="Override dataset path from config")
    parser.add_argument("--backbone",    default=None, help="Override backbone from config")
    parser.add_argument("--epochs",      type=int, default=None)
    parser.add_argument("--batch-size",  type=int, default=None)
    parser.add_argument("--no-finetune", action="store_true", help="Skip fine-tuning phase")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # CLI overrides
    if args.data_dir:
        cfg["dataset"]["path"] = args.data_dir
    if args.backbone:
        cfg["model"]["backbone"] = args.backbone
    if args.epochs:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size:
        cfg["training"]["batch_size"] = args.batch_size

    # Paths
    os.makedirs(cfg["paths"]["model_save_dir"], exist_ok=True)
    os.makedirs(cfg["paths"]["log_dir"], exist_ok=True)
    os.makedirs(cfg["paths"]["results_dir"], exist_ok=True)

    backbone_name = cfg["model"]["backbone"]
    results_dir   = cfg["paths"]["results_dir"]
    model_dir     = cfg["paths"]["model_save_dir"]
    log_dir       = cfg["paths"]["log_dir"]

    print(f"\n{'='*60}")
    print(f"  Healthcare Image Disease Classification")
    print(f"  Backbone : {backbone_name}")
    print(f"  Dataset  : {cfg['dataset']['path']}")
    print(f"{'='*60}\n")

    # ── 1. Build DataFrame ────────────────────────────────────────
    print("[1/5] Loading dataset...")
    df = build_dataframe(
        cfg["dataset"]["path"],
        cfg["dataset"]["classes"],
        cfg["dataset"].get("image_subdir", "images"),
    )
    stats = get_dataset_stats(df)
    print(stats.to_string(index=False))

    train_df, val_df, test_df = split_dataframe(
        df,
        val_split=cfg["dataset"]["val_split"],
        test_split=cfg["dataset"]["test_split"],
        random_seed=cfg["dataset"]["random_seed"],
    )
    print(f"\n  Train: {len(train_df)}  |  Val: {len(val_df)}  |  Test: {len(test_df)}\n")

    # ── 2. Build tf.data pipelines ────────────────────────────────
    print("[2/5] Building data pipelines...")
    img_size    = tuple(cfg["preprocessing"]["image_size"])
    batch_size  = cfg["training"]["batch_size"]
    num_classes = cfg["model"]["num_classes"]
    aug_cfg     = cfg["augmentation"]
    standardize = cfg["preprocessing"]["standardize"]

    train_ds = build_tf_dataset(train_df, img_size, num_classes, batch_size,
                                augment=True, aug_config=aug_cfg,
                                standardize=standardize, shuffle=True)
    val_ds   = build_tf_dataset(val_df,   img_size, num_classes, batch_size,
                                augment=False, standardize=standardize, shuffle=False)
    test_ds  = build_tf_dataset(test_df,  img_size, num_classes, batch_size,
                                augment=False, standardize=standardize, shuffle=False)

    # ── 3. Build model ────────────────────────────────────────────
    print(f"[3/5] Building {backbone_name} model...")
    model = build_model(
        backbone_name=backbone_name,
        image_size=img_size,
        num_classes=num_classes,
        dropout_rate=cfg["model"]["dropout_rate"],
        dense_units=cfg["model"]["dense_units"],
        pretrained=cfg["model"]["pretrained"],
        freeze_backbone=True,
    )
    model = compile_model(model, learning_rate=cfg["training"]["initial_learning_rate"])
    model.summary(show_trainable=True)

    class_weights = None
    if cfg["training"]["use_class_weights"]:
        class_weights = compute_class_weights(train_df["label"].values, num_classes)
        print(f"\n  Class weights: {class_weights}")

    # ── 4. Phase 1: Train head only ───────────────────────────────
    freeze_epochs = cfg["model"]["freeze_backbone_epochs"]
    total_epochs  = cfg["training"]["epochs"]

    checkpoint_path = os.path.join(model_dir, f"{backbone_name}_best.keras")
    callbacks = get_callbacks(
        checkpoint_path=checkpoint_path,
        log_dir=os.path.join(log_dir, backbone_name),
        early_patience=cfg["callbacks"]["early_stopping"]["patience"],
        reduce_lr_patience=cfg["callbacks"]["reduce_lr"]["patience"],
        reduce_lr_factor=cfg["callbacks"]["reduce_lr"]["factor"],
        min_lr=cfg["callbacks"]["reduce_lr"]["min_lr"],
    )

    print(f"\n[4/5] Phase 1: Training head ({freeze_epochs} epochs, backbone frozen)...")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=freeze_epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    # ── 4b. Phase 2: Fine-tune full model ─────────────────────────
    if not args.no_finetune and total_epochs > freeze_epochs:
        print(f"\n[4/5] Phase 2: Fine-tuning full model ({total_epochs - freeze_epochs} epochs)...")
        model = unfreeze_backbone(model, learning_rate=cfg["training"]["fine_tune_learning_rate"])
        history2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=total_epochs - freeze_epochs,
            initial_epoch=0,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=1,
        )
        # Merge histories
        for k in history1.history:
            if k in history2.history:
                history1.history[k] = history1.history[k] + history2.history[k]

    # ── 5. Evaluate on test set ───────────────────────────────────
    print("\n[5/5] Evaluating on test set...")
    best_model = tf.keras.models.load_model(checkpoint_path)

    y_pred_probs = best_model.predict(test_ds, verbose=1)
    y_true = test_df["label"].values
    class_names = cfg["dataset"]["classes"]

    metrics = evaluate_model(y_true, y_pred_probs, class_names)
    print_metrics_summary(metrics, class_names)

    # Save artifacts
    plot_training_history(
        history1,
        save_path=os.path.join(results_dir, f"{backbone_name}_training_history.png"),
    )
    plot_confusion_matrix(
        metrics["confusion_matrix"], class_names,
        save_path=os.path.join(results_dir, f"{backbone_name}_confusion_matrix.png"),
    )
    plot_roc_curves(
        y_true, y_pred_probs, class_names,
        save_path=os.path.join(results_dir, f"{backbone_name}_roc_curves.png"),
    )
    save_metrics_csv(
        metrics, class_names,
        save_path=os.path.join(results_dir, f"{backbone_name}_metrics.csv"),
    )

    final_path = os.path.join(model_dir, f"{backbone_name}_final.keras")
    best_model.save(final_path)
    print(f"\nFinal model saved to: {final_path}")
    print("Done.")


if __name__ == "__main__":
    main()
