#!/usr/bin/env python3

"""Utilities for preprocessing CAPTCHA images."""

from pathlib import Path

import cv2
import numpy as np


def preprocess_image(image_file, output_dir):
    """Preprocess a CAPTCHA image and save the processed result."""

    image_path = Path(image_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    base_name = image_path.name

    img_grey = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img_grey is None:
        raise ValueError(f"Unable to read image file: {image_path}")

    thresh_img = cv2.adaptiveThreshold(
        img_grey, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 145, 0
    )
    close_img = cv2.morphologyEx(thresh_img, cv2.MORPH_CLOSE, np.ones((5, 2), np.uint8))
    dilate_img = cv2.dilate(close_img, np.ones((2, 2), np.uint8), iterations=1)
    gauss_img = cv2.GaussianBlur(dilate_img, (1, 1), 0)

    out_file_path = output_path / base_name
    cv2.imwrite(str(out_file_path), gauss_img)
    return out_file_path


def main():
    path_dir = Path("data/processed")
    in_path = Path("data/raw")
    path_dir.mkdir(parents=True, exist_ok=True)
    for full_path in in_path.rglob("*.png"):
        preprocess_image(full_path, path_dir)


if __name__ == "__main__":
    main()