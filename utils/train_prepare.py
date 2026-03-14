#!/usr/bin/env python3

"""Prepare preprocessed CAPTCHA images and labels for model training."""

from pathlib import Path

import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from utils.config import load_config


DEFAULT_CONFIG = load_config()
DEFAULT_PATHS = DEFAULT_CONFIG["paths"]
DEFAULT_CAPTCHA = DEFAULT_CONFIG["captcha"]
DEFAULT_DATASET = DEFAULT_CONFIG["dataset"]
DEFAULT_TRAINING = DEFAULT_CONFIG["training"]

IMG_WIDTH = DEFAULT_CAPTCHA["width"]
IMG_HEIGHT = DEFAULT_CAPTCHA["height"]
CHARACTERS = list(DEFAULT_CAPTCHA["characters"])
CHAR_TO_NUM = dict((c, i) for i, c in enumerate(CHARACTERS))
NUM_TO_CHAR = dict((i, c) for i, c in enumerate(CHARACTERS))


def get_labels(arr, ax=1):
    """Decode a label array into a character string."""

    seq = ""
    labels = np.argmax(arr, axis=ax) if ax is not None else arr
    for item in labels:
        seq += str(NUM_TO_CHAR[int(item)])
    return seq


def one_hot_label(label):
    """Encode a label string using one-hot encoding."""

    label_oh = np.zeros((len(label), len(CHARACTERS)), dtype=np.int8)
    for index, char in enumerate(label):
        label_oh[index, CHAR_TO_NUM[char]] = 1
    return label_oh


def get_sets(images, labels,
             test_size=DEFAULT_DATASET["train_test_size"],
             validation_size=DEFAULT_DATASET["validation_size_from_holdout"],
             random_state=DEFAULT_DATASET["random_state"]):
    """Split images and labels into training, validation and test sets."""

    X_train, X_test, y_train, y_test = train_test_split(
        images, labels, shuffle=True, test_size=test_size, random_state=random_state
    )
    X_test, X_val, y_test, y_val = train_test_split(
        X_test, y_test, shuffle=True, test_size=validation_size, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def encode_single_image(img_path, label, label_encoding="sparse"):
    """Prepare a single image and its label for training or inference."""

    img = tf.io.read_file(str(img_path))
    img = tf.io.decode_png(img, channels=1)
    img = tf.image.convert_image_dtype(img, tf.float32)
    img = tf.image.resize(img, [IMG_HEIGHT, IMG_WIDTH])
    img = tf.transpose(img, perm=[1, 0, 2])

    if label:
        if label_encoding == "onehot":
            label_encoded = one_hot_label(label)
        else:
            label_encoded = list(map(lambda x: CHAR_TO_NUM[x], label))
    else:
        label_encoded = None

    return img, label_encoded


def get_plot_sample(sample_images, sample_labels, output_file, label_encoding="sparse"):
    """Create a plot from a list of sample images."""

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(20, 10))
    pos = 1

    for index in range(len(sample_labels)):
        if label_encoding == "onehot":
            label = get_labels(sample_labels[index], ax=1)
            encoded_label = sample_labels[index].tolist()
        else:
            label = "".join(map(lambda x: NUM_TO_CHAR[int(x)], sample_labels[index]))
            encoded_label = sample_labels[index]

        fig.add_subplot(3, 4, pos)
        pos += 1
        plt.imshow(tf.transpose(sample_images[index], perm=[1, 0, 2]), cmap="gray")
        plt.title(f"Label: {label}\n Encoded: {encoded_label}")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)


def parser_args():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Encode processed CAPTCHA images into train/val/test arrays")
    parser.add_argument("--processed-dir", type=Path, default=Path(DEFAULT_PATHS["processed_dir"]))
    parser.add_argument("--dataset-dir", type=Path, default=Path(DEFAULT_PATHS["dataset_dir"]))
    parser.add_argument("--plot-path", type=Path, default=Path(DEFAULT_PATHS["sample_plot_path"]))
    parser.add_argument("--label-encoding", choices=["sparse", "onehot"],
                        default=DEFAULT_TRAINING["label_encoding"])
    return parser.parse_args()


def main():
    args = parser_args()
    data_dir = args.processed_dir
    dataset_dir = args.dataset_dir
    plot_path = args.plot_path
    label_encoding = args.label_encoding

    images_list = sorted(list(data_dir.glob("*.png")))
    labels_list = [img.stem for img in images_list]

    images_encoded = []
    labels_encoded = []
    for image_path, label in zip(images_list, labels_list):
        img_e, label_e = encode_single_image(image_path, label, label_encoding=label_encoding)
        images_encoded.append(img_e)
        labels_encoded.append(label_e)

    X_train, X_val, X_test, y_train, y_val, y_test = get_sets(images_encoded, labels_encoded)

    dataset_train = dataset_dir / "train"
    dataset_test = dataset_dir / "test"
    dataset_validate = dataset_dir / "validate"
    for directory in [dataset_train, dataset_test, dataset_validate]:
        directory.mkdir(parents=True, exist_ok=True)

    if len(X_train) > 0:
        get_plot_sample(X_train[0:6], y_train[0:6], plot_path, label_encoding=label_encoding)

    with (dataset_train / "X_train.npy").open("wb") as f1:
        np.save(f1, np.array(X_train))
    with (dataset_train / "y_train.npy").open("wb") as f2:
        np.save(f2, np.array(y_train))

    with (dataset_test / "X_test.npy").open("wb") as f3:
        np.save(f3, np.array(X_test))
    with (dataset_test / "y_test.npy").open("wb") as f4:
        np.save(f4, np.array(y_test))

    with (dataset_validate / "X_val.npy").open("wb") as f5:
        np.save(f5, np.array(X_val))
    with (dataset_validate / "y_val.npy").open("wb") as f6:
        np.save(f6, np.array(y_val))


if __name__ == "__main__":
    main()