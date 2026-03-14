#!/usr/bin/env python3
"""Run the dataset preparation pipeline.

This script:
- generates CAPTCHA images into the raw dataset directory,
- analyzes filenames and saves metadata and plots,
- preprocesses raw images into the processed dataset directory.
"""

import argparse
from pathlib import Path

import pandas as pd

from utils.analyze_dataset import get_data, plot_char_distribution, plot_example_images
from utils.config import load_config
from utils.create_dataset import get_captcha_image, get_captcha_string
from utils.prepare_dataset import preprocess_image


DEFAULT_CONFIG = load_config()
DEFAULT_PATHS = DEFAULT_CONFIG["paths"]
DEFAULT_CAPTCHA = DEFAULT_CONFIG["captcha"]


def parser_args():
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Generate and preprocess a CAPTCHA dataset")
    parser.add_argument("--raw-dir", type=Path, default=Path(DEFAULT_PATHS["raw_dir"]))
    parser.add_argument("--processed-dir", type=Path, default=Path(DEFAULT_PATHS["processed_dir"]))
    parser.add_argument("--plots-dir", type=Path, default=Path(DEFAULT_PATHS["plots_dir"]))
    parser.add_argument("--dataframe-path", type=Path, default=Path(DEFAULT_PATHS["dataframe_path"]))
    parser.add_argument("--num-images", type=int, default=DEFAULT_CAPTCHA["default_num_images"])
    parser.add_argument("--captcha-length", type=int, default=DEFAULT_CAPTCHA["length"])
    return parser.parse_args()


def main():
    args = parser_args()

    raw_dir = args.raw_dir
    processed_dir = args.processed_dir
    plots_dir = args.plots_dir
    dataframe_path = args.dataframe_path

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    dataframe_path.parent.mkdir(parents=True, exist_ok=True)

    for _ in range(args.num_images):
        string_captcha = get_captcha_string(args.captcha_length)
        out_path = raw_dir / f"{string_captcha}.png"
        if not out_path.exists():
            get_captcha_image(string_captcha, out_path)

    columns_names = [
        "path", "filename", "extension", "label", "labelsize",
        "char1", "char2", "char3", "char4", "char5"
    ]

    all_files = sorted(raw_dir.rglob("*.png"))
    rows = [get_data(full_path) for full_path in all_files]
    df = pd.DataFrame(rows, columns=columns_names)

    if len(all_files) > 0:
        plot_char_distribution(df, plots_dir / "char_distribution.png")
        plot_example_images(all_files[0:6], plots_dir / "example_images.png")
        for full_path in all_files:
            preprocess_image(full_path, processed_dir)

    df.to_csv(dataframe_path, index=False)


if __name__ == "__main__":
    main()