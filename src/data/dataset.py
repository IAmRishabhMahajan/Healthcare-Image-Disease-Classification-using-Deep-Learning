"""TensorFlow dataset pipeline with augmentation."""

import numpy as np
import tensorflow as tf
import pandas as pd
from typing import Optional

# ImageNet normalization constants
IMAGENET_MEAN = tf.constant([0.485, 0.456, 0.406], dtype=tf.float32)
IMAGENET_STD = tf.constant([0.229, 0.224, 0.225], dtype=tf.float32)


def _load_and_decode(filepath: tf.Tensor, image_size: tuple) -> tf.Tensor:
    raw = tf.io.read_file(filepath)
    image = tf.image.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32) / 255.0
    return image


def _standardize(image: tf.Tensor) -> tf.Tensor:
    return (image - IMAGENET_MEAN) / IMAGENET_STD


def _augment(image: tf.Tensor, aug_config: dict) -> tf.Tensor:
    if aug_config.get("horizontal_flip", True):
        image = tf.image.random_flip_left_right(image)

    rotation_deg = aug_config.get("rotation_range", 10)
    if rotation_deg > 0:
        import math
        angle_rad = rotation_deg * math.pi / 180.0
        image = _random_rotate(image, angle_rad)

    zoom = aug_config.get("zoom_range", 0.10)
    if zoom > 0:
        image = _random_zoom(image, zoom)

    brightness = aug_config.get("brightness_range", 0.15)
    if brightness > 0:
        image = tf.image.random_brightness(image, max_delta=brightness)

    image = tf.clip_by_value(image, 0.0, 1.0)
    return image


def _random_rotate(image: tf.Tensor, max_angle: float) -> tf.Tensor:
    import math
    angle = tf.random.uniform([], -max_angle, max_angle)
    cos_a = tf.math.cos(angle)
    sin_a = tf.math.sin(angle)
    h = tf.cast(tf.shape(image)[0], tf.float32)
    w = tf.cast(tf.shape(image)[1], tf.float32)
    cx, cy = w / 2.0, h / 2.0

    transform = [
        cos_a, -sin_a, cx - cx * cos_a + cy * sin_a,
        sin_a,  cos_a, cy - cx * sin_a - cy * cos_a,
        0.0, 0.0,
    ]
    transform = tf.stack(transform)
    image = tf.raw_ops.ImageProjectiveTransformV3(
        images=tf.expand_dims(image, 0),
        transforms=tf.expand_dims(transform, 0),
        output_shape=tf.shape(image)[:2],
        interpolation="BILINEAR",
        fill_mode="REFLECT",
        fill_value=0.0,
    )
    return tf.squeeze(image, 0)


def _random_zoom(image: tf.Tensor, zoom: float) -> tf.Tensor:
    scale = tf.random.uniform([], 1.0 - zoom, 1.0 + zoom)
    h = tf.cast(tf.shape(image)[0], tf.float32)
    w = tf.cast(tf.shape(image)[1], tf.float32)
    new_h = tf.cast(h * scale, tf.int32)
    new_w = tf.cast(w * scale, tf.int32)
    image = tf.image.resize(image, [new_h, new_w])
    image = tf.image.resize_with_crop_or_pad(image, tf.shape(image)[0], tf.shape(image)[1])
    return image


def build_tf_dataset(
    df: pd.DataFrame,
    image_size: tuple,
    num_classes: int,
    batch_size: int,
    augment: bool = False,
    aug_config: Optional[dict] = None,
    standardize: bool = True,
    shuffle: bool = True,
    cache: bool = False,
) -> tf.data.Dataset:
    """Build a tf.data.Dataset from a DataFrame of (filepath, label)."""
    filepaths = df["filepath"].values
    labels = tf.keras.utils.to_categorical(df["label"].values, num_classes=num_classes)

    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), reshuffle_each_iteration=True)

    def _process(fp, label):
        image = _load_and_decode(fp, image_size)
        if augment and aug_config:
            image = _augment(image, aug_config)
        if standardize:
            image = _standardize(image)
        return image, label

    ds = ds.map(_process, num_parallel_calls=tf.data.AUTOTUNE)

    if cache:
        ds = ds.cache()

    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def load_single_image(
    filepath: str,
    image_size: tuple = (224, 224),
    standardize: bool = True,
) -> np.ndarray:
    """Load and preprocess a single image for inference."""
    raw = tf.io.read_file(filepath)
    image = tf.image.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.resize(image, image_size)
    image = tf.cast(image, tf.float32) / 255.0
    if standardize:
        image = _standardize(image)
    return tf.expand_dims(image, 0).numpy()
