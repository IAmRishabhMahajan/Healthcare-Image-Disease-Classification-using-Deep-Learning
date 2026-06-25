"""
Run inference on a single image or a folder of images, with Grad-CAM.

Usage:
    python predict.py --model models/DenseNet121_best.keras --image path/to/xray.png
    python predict.py --model models/DenseNet121_best.keras --folder path/to/images/
    python predict.py --model models/DenseNet121_best.keras --image xray.png --gradcam
"""

import os
import argparse
import glob
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from src.data.preprocessing import load_config
from src.data.dataset import load_single_image
from src.utils.visualization import make_gradcam_heatmap, plot_gradcam


GRADCAM_LAYER = {
    "DenseNet121":    "conv5_block16_concat",
    "ResNet50":       "conv5_block3_out",
    "EfficientNetB0": "top_conv",
    "EfficientNetB3": "top_conv",
    "VGG16":          "block5_conv3",
    "InceptionV3":    "mixed10",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Predict disease class for X-ray image(s).")
    parser.add_argument("--model",   required=True, help="Path to saved .keras model")
    parser.add_argument("--config",  default="config/config.yaml")
    parser.add_argument("--image",   default=None, help="Single image path")
    parser.add_argument("--folder",  default=None, help="Folder of images")
    parser.add_argument("--gradcam", action="store_true", help="Show Grad-CAM heatmap")
    parser.add_argument("--backbone", default="DenseNet121",
                        help="Backbone name (needed for Grad-CAM layer selection)")
    return parser.parse_args()


def predict_single(model, filepath: str, class_names: list,
                   img_size: tuple, standardize: bool,
                   gradcam: bool, backbone: str) -> dict:
    img_array = load_single_image(filepath, img_size, standardize=standardize)
    probs     = model.predict(img_array, verbose=0)[0]
    pred_idx  = int(np.argmax(probs))
    result = {
        "filepath":   filepath,
        "prediction": class_names[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {cls: float(p) for cls, p in zip(class_names, probs)},
    }

    if gradcam:
        conv_layer = GRADCAM_LAYER.get(backbone)
        if conv_layer is None:
            print(f"  [warn] No Grad-CAM layer configured for '{backbone}', skipping.")
        else:
            try:
                heatmap = make_gradcam_heatmap(img_array, model, conv_layer, pred_idx)
                # Load original (un-normalised) for display
                raw = tf.io.read_file(filepath)
                orig = tf.image.decode_image(raw, channels=3, expand_animations=False)
                orig = tf.image.resize(orig, img_size).numpy().astype("uint8")
                plot_gradcam(orig, heatmap, result["prediction"], result["confidence"])
            except Exception as e:
                print(f"  [warn] Grad-CAM failed: {e}")

    return result


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    class_names = cfg["dataset"]["classes"]
    img_size    = tuple(cfg["preprocessing"]["image_size"])
    standardize = cfg["preprocessing"]["standardize"]

    print(f"\nLoading model: {args.model}")
    model = tf.keras.models.load_model(args.model)

    # Collect files
    if args.image:
        filepaths = [args.image]
    elif args.folder:
        exts = ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG")
        filepaths = []
        for ext in exts:
            filepaths.extend(glob.glob(os.path.join(args.folder, ext)))
        filepaths.sort()
    else:
        print("Provide --image or --folder.")
        return

    if not filepaths:
        print("No images found.")
        return

    print(f"\nRunning predictions on {len(filepaths)} image(s)...\n")
    print(f"{'File':<40} {'Prediction':<20} {'Confidence':>10}")
    print("-" * 72)

    all_results = []
    for fp in filepaths:
        result = predict_single(
            model, fp, class_names, img_size, standardize,
            gradcam=args.gradcam, backbone=args.backbone,
        )
        all_results.append(result)
        fname = os.path.basename(fp)
        print(f"{fname:<40} {result['prediction']:<20} {result['confidence']:>9.1%}")
        # Per-class breakdown
        for cls, prob in result["probabilities"].items():
            print(f"    {cls:<36} {prob:>9.1%}")
        print()

    print(f"\nDone. Processed {len(all_results)} image(s).")


if __name__ == "__main__":
    main()
