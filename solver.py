#!/usr/bin/env python3

"""Solve a CAPTCHA image using a trained CNN model."""

import argparse
from pathlib import Path

import numpy as np

from utils.config import load_config
from utils.prepare_dataset import preprocess_image
from utils.train_prepare import encode_single_image, get_labels


DEFAULT_CONFIG = load_config()
DEFAULT_PATHS = DEFAULT_CONFIG["paths"]
DEFAULT_TRAINING = DEFAULT_CONFIG["training"]


MODEL_FILE = Path(DEFAULT_PATHS["model_path"])


def input_file(path):
    """Validate that ``path`` points to an existing file."""

    input_path = Path(path).expanduser().resolve()
    if not input_path.exists() or not input_path.is_file():
        raise argparse.ArgumentTypeError(f"File {input_path} does not exist.")
    return input_path


def solver_parser():
    """Create and return parsed command-line arguments."""

    parser = argparse.ArgumentParser(description="Solve a single CAPTCHA image using a trained model")
    parser.add_argument("--input", "-i", required=True, type=input_file,
                        help="path to the CAPTCHA image to solve")
    parser.add_argument("--model-path", type=Path, default=MODEL_FILE,
                        help="path to the trained Keras model")
    parser.add_argument("--processed-dir", type=Path, default=Path(DEFAULT_PATHS["processed_dir"]),
                        help="directory for storing the temporary preprocessed image")
    parser.add_argument("--label-encoding", choices=["sparse", "onehot"],
                        default=DEFAULT_TRAINING["label_encoding"],
                        help="label encoding used during training")
    return parser.parse_args()


def get_prediction(model, raw_image_path, processed_dir, label_encoding="sparse"):
    """Load and predict the label for the given CAPTCHA image."""

    processed_dir.mkdir(parents=True, exist_ok=True)
    image_prep = preprocess_image(raw_image_path, processed_dir)
    image, _ = encode_single_image(image_prep, label=None, label_encoding=label_encoding)
    image_prep = np.expand_dims(image, axis=0)
    prediction = model.predict(image_prep, verbose=0)
    return get_labels(prediction[0], ax=1)


def main():
    args = solver_parser()
    import tensorflow as tf

    model = tf.keras.models.load_model(args.model_path)
    prediction = get_prediction(model, args.input, args.processed_dir, args.label_encoding)
    print(prediction)


if __name__ == "__main__":
    main()