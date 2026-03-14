#!/usr/bin/env python3

"""Helpers for analyzing CAPTCHA images and filename-derived labels."""

from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

plt.style.use("classic")
sns.set()


def get_data(input_file):
    """Extract metadata from a CAPTCHA image filename."""

    input_path = Path(input_file).resolve()
    filename = input_path.name
    label = input_path.stem
    extension = input_path.suffix.lstrip(".")
    labelsize = len(label)
    chars = list(label[:5].ljust(5))
    return [
        str(input_path), filename, extension, label, labelsize,
        chars[0], chars[1], chars[2], chars[3], chars[4]
    ]


def plot_char_distribution(df, output_file):
    """Create and save a plot showing character distribution."""

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stacked = df[["char1", "char2", "char3", "char4", "char5"]].stack()
    char_count = stacked.value_counts().reset_index()
    char_count.columns = ["character", "count"]

    plt.figure(figsize=(12, 5))
    sns.barplot(data=char_count, x="character", y="count")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_example_images(sample, output_file):
    """Create a plot of several example CAPTCHA images."""

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(20, 5))
    axes = axes.flatten()

    for ax, filename in zip(axes, sample):
        img = mpimg.imread(filename)
        ax.imshow(img)
        ax.set_title(f"filename={Path(filename).name} shape={img.shape}")
        ax.axis("off")

    for ax in axes[len(sample):]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)


def main():
    columns_names = ["path", "filename", "extension", "label", "labelsize", "char1", "char2", "char3", "char4", "char5"]
    raw_dir = Path("data/raw")
    all_files = sorted(raw_dir.rglob("*.png"))
    rows = [get_data(full_path) for full_path in all_files]
    df = pd.DataFrame(rows, columns=columns_names)

    if len(all_files) > 0:
        plot_char_distribution(df, Path("plots/char_distribution.png"))
        plot_example_images(all_files[0:6], Path("plots/example_images.png"))

    Path("data").mkdir(parents=True, exist_ok=True)
    df.to_csv(Path("data/dataframe_all.csv"), index=False)


if __name__ == "__main__":
    main()