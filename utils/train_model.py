#!/usr/bin/env python3

"""Train a convolutional neural network for CAPTCHA recognition."""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras.layers import BatchNormalization, Conv2D, Dense, Dropout, Input, MaxPooling2D, Reshape
from keras.models import Model
from keras.optimizers import Adam

from utils.config import load_config


DEFAULT_CONFIG = load_config()
DEFAULT_PATHS = DEFAULT_CONFIG["paths"]
DEFAULT_CAPTCHA = DEFAULT_CONFIG["captcha"]
DEFAULT_TRAINING = DEFAULT_CONFIG["training"]

IMG_WIDTH = DEFAULT_CAPTCHA["width"]
IMG_HEIGHT = DEFAULT_CAPTCHA["height"]
INPUT_SHAPE = (IMG_WIDTH, IMG_HEIGHT, 1)
CONV_BLOCKS = DEFAULT_TRAINING["conv_blocks"]
DROPOUT_VAL = DEFAULT_TRAINING["dropout"]
FULLY_CONNECT_NUM = DEFAULT_TRAINING["dense_units"]
NUM_CHARS = len(DEFAULT_CAPTCHA["characters"])
LABEL_SIZE = DEFAULT_CAPTCHA["length"]
LEARNING_RATE = DEFAULT_TRAINING["learning_rate"]
BATCH_SIZE = DEFAULT_TRAINING["batch_size"]
EPOCHS = DEFAULT_TRAINING["epochs"]


def get_training_settings(label_encoding):
    """Get the loss and metric names for the requested label encoding."""

    if label_encoding == "onehot":
        return "categorical_crossentropy", ["categorical_accuracy"]
    return "sparse_categorical_crossentropy", ["sparse_categorical_accuracy"]


def build_model(out_model_plot=Path(DEFAULT_PATHS["model_plot_path"]), label_encoding="sparse"):
    """Build and compile the convolutional neural network model."""

    loss_metric, train_metrics = get_training_settings(label_encoding)

    input_layer = Input(shape=INPUT_SHAPE, dtype="float32")
    x = input_layer
    for block in CONV_BLOCKS:
        x = Conv2D(filters=block["filters"], kernel_size=tuple(block["kernel"]), padding="same", activation="relu")(x)
        x = BatchNormalization()(x)
        x = MaxPooling2D(pool_size=tuple(block["pool"]))(x)

    # The first axis is the image width, so splitting it into LABEL_SIZE equal parts
    # gives each character position its own vertical strip of the feature map.
    if x.shape[1] % LABEL_SIZE != 0:
        raise ValueError(f"Feature map width {x.shape[1]} is not divisible by CAPTCHA length {LABEL_SIZE}; "
                         "adjust the pool sizes in config.json")
    size_target = (x.shape[1] // LABEL_SIZE) * x.shape[2] * x.shape[3]
    x = Reshape(target_shape=(LABEL_SIZE, size_target))(x)
    x = Dropout(DROPOUT_VAL)(x)
    x = Dense(FULLY_CONNECT_NUM, activation="relu")(x)
    x = Dropout(DROPOUT_VAL)(x)
    output_layer = Dense(NUM_CHARS, activation="softmax")(x)

    model = Model(inputs=input_layer, outputs=output_layer, name="model_CNN_CAPTCHA")

    out_model_plot = Path(out_model_plot)
    out_model_plot.parent.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.plot_model(
        model,
        to_file=str(out_model_plot),
        show_shapes=True,
        show_layer_names=True,
        rankdir="TB",
        expand_nested=True,
        dpi=96,
    )

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss=loss_metric,
        metrics=train_metrics,
    )
    return model


def get_callbacks(checkpoint_path, monitor, patience=5):
    """Create callbacks that keep the best model and stop when it stops improving.

    :param checkpoint_path: Path
        where the best model is saved
    :param monitor: str
        validation metric to watch, e.g. ``val_sparse_categorical_accuracy``
    :param patience: int
        epochs without improvement before training stops
    """

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path), monitor=monitor, mode="max", save_best_only=True, verbose=1
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor=monitor, mode="max", patience=patience, restore_best_weights=True, verbose=1
    )
    return [checkpoint, early_stopping]


def plot_metrics(result_history, metric, output_path):
    """Plot training and validation metrics from a Keras History object."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_perf = result_history.history[str(metric)]
    validation_perf = result_history.history["val_" + str(metric)]

    plt.figure(figsize=(20, 10))
    plt.plot(train_perf, label=str(metric))
    plt.plot(validation_perf, label="val_" + str(metric))
    plt.title("Training and Validation " + str(metric))
    plt.xlabel("Epoch")
    plt.ylabel(str(metric))
    plt.legend(loc="lower right")
    plt.savefig(output_path)
    plt.close()


def parser_args():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Train a CNN model for CAPTCHA recognition")
    dataset_dir = Path(DEFAULT_PATHS["dataset_dir"])
    parser.add_argument("--train-x", type=Path, default=dataset_dir / "train" / "X_train.npy")
    parser.add_argument("--train-y", type=Path, default=dataset_dir / "train" / "y_train.npy")
    parser.add_argument("--test-x", type=Path, default=dataset_dir / "test" / "X_test.npy")
    parser.add_argument("--test-y", type=Path, default=dataset_dir / "test" / "y_test.npy")
    parser.add_argument("--val-x", type=Path, default=dataset_dir / "validate" / "X_val.npy")
    parser.add_argument("--val-y", type=Path, default=dataset_dir / "validate" / "y_val.npy")
    parser.add_argument("--model-path", type=Path, default=Path(DEFAULT_PATHS["model_path"]))
    parser.add_argument("--model-plot-path", type=Path, default=Path(DEFAULT_PATHS["model_plot_path"]))
    parser.add_argument("--plot-path", type=Path, default=Path(DEFAULT_PATHS["train_plot_path"]))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--label-encoding", choices=["sparse", "onehot"],
                        default=DEFAULT_TRAINING["label_encoding"])
    return parser.parse_args()


def main():
    args = parser_args()

    with args.train_x.open("rb") as f1:
        X_train = np.load(f1)
    with args.train_y.open("rb") as f2:
        y_train = np.load(f2)
    with args.test_x.open("rb") as f3:
        X_test = np.load(f3)
    with args.test_y.open("rb") as f4:
        y_test = np.load(f4)
    with args.val_x.open("rb") as f5:
        X_val = np.load(f5)
    with args.val_y.open("rb") as f6:
        y_val = np.load(f6)

    loss_metric, train_metrics = get_training_settings(args.label_encoding)
    model = build_model(args.model_plot_path, label_encoding=args.label_encoding)
    callbacks = get_callbacks(args.model_path, monitor="val_" + train_metrics[0])
    train_result = model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_val, y_val),
        shuffle=True,
        callbacks=callbacks,
    )

    plot_metrics(train_result, train_metrics[0], args.plot_path)

    loss, acc = model.evaluate(X_test, y_test, verbose=2)
    print(f"Loss: {loss:.4f}")
    print("Model accuracy: {:5.2f}%".format(100 * acc))
    print(f"Loss function: {loss_metric}")


if __name__ == "__main__":
    main()