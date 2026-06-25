"""Model factory: builds transfer-learning classifiers for medical image classification."""

import tensorflow as tf
from tensorflow.keras import layers, Model
from typing import Optional

BACKBONE_MAP = {
    "DenseNet121":    tf.keras.applications.DenseNet121,
    "ResNet50":       tf.keras.applications.ResNet50,
    "EfficientNetB0": tf.keras.applications.EfficientNetB0,
    "EfficientNetB3": tf.keras.applications.EfficientNetB3,
    "VGG16":          tf.keras.applications.VGG16,
    "InceptionV3":    tf.keras.applications.InceptionV3,
}


def build_model(
    backbone_name: str = "DenseNet121",
    image_size: tuple = (224, 224),
    num_classes: int = 4,
    dropout_rate: float = 0.5,
    dense_units: list = None,
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> Model:
    """
    Build a classification model with a pretrained backbone.

    Args:
        backbone_name: One of the keys in BACKBONE_MAP.
        image_size: (H, W) of input images (3 channels assumed).
        num_classes: Number of output classes.
        dropout_rate: Dropout rate before the final dense layer.
        dense_units: List of hidden dense layer sizes.
        pretrained: Use ImageNet weights.
        freeze_backbone: Freeze backbone weights initially.

    Returns:
        Compiled Keras Model.
    """
    if dense_units is None:
        dense_units = [512, 256]

    if backbone_name not in BACKBONE_MAP:
        raise ValueError(f"Unknown backbone '{backbone_name}'. Choose from: {list(BACKBONE_MAP)}")

    weights = "imagenet" if pretrained else None
    backbone_cls = BACKBONE_MAP[backbone_name]

    input_shape = (*image_size, 3)
    backbone = backbone_cls(
        weights=weights,
        include_top=False,
        input_shape=input_shape,
    )
    backbone.trainable = not freeze_backbone

    inputs = tf.keras.Input(shape=input_shape, name="input_image")
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.BatchNormalization(name="bn_head")(x)

    for i, units in enumerate(dense_units):
        x = layers.Dense(units, activation="relu", name=f"dense_{i}")(x)
        x = layers.BatchNormalization(name=f"bn_{i}")(x)
        x = layers.Dropout(dropout_rate, name=f"dropout_{i}")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs, outputs=outputs, name=f"{backbone_name}_classifier")
    return model


def unfreeze_backbone(model: Model, learning_rate: float = 1e-4) -> Model:
    """Unfreeze all backbone layers and recompile for fine-tuning."""
    for layer in model.layers:
        layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc", multi_label=False),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def compile_model(model: Model, learning_rate: float = 1e-3) -> Model:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc", multi_label=False),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def get_callbacks(
    checkpoint_path: str,
    log_dir: str,
    early_patience: int = 8,
    reduce_lr_patience: int = 4,
    reduce_lr_factor: float = 0.3,
    min_lr: float = 1e-7,
) -> list:
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=early_patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=reduce_lr_factor,
            patience=reduce_lr_patience,
            min_lr=min_lr,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
        ),
    ]
