#!/usr/bin/env python3

"""Functions for generating CAPTCHA strings and CAPTCHA images."""

import random
from pathlib import Path

from captcha.image import ImageCaptcha

from utils.config import load_config


DEFAULT_CONFIG = load_config()
DEFAULT_CAPTCHA = DEFAULT_CONFIG["captcha"]
CHAR_SET = DEFAULT_CAPTCHA["characters"]
CAPTCHA_WIDTH = DEFAULT_CAPTCHA["width"]
CAPTCHA_HEIGHT = DEFAULT_CAPTCHA["height"]
DEFAULT_LENGTH = DEFAULT_CAPTCHA["length"]
DEFAULT_RAW_DIR = Path(DEFAULT_CONFIG["paths"]["raw_dir"])


def get_captcha_string(length=DEFAULT_LENGTH):
    """Create a random character string of a given length."""

    return "".join(random.sample(CHAR_SET * length, length))


def get_captcha_image(input_string, output_path):
    """Create a CAPTCHA image from the provided string and save it."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image = ImageCaptcha(width=CAPTCHA_WIDTH, height=CAPTCHA_HEIGHT)
    image.write(input_string, str(output_path))


def main():
    DEFAULT_RAW_DIR.mkdir(parents=True, exist_ok=True)
    for _ in range(DEFAULT_CAPTCHA["default_num_images"]):
        string_captcha = get_captcha_string(DEFAULT_LENGTH)
        out_path = DEFAULT_RAW_DIR / f"{string_captcha}.png"
        get_captcha_image(string_captcha, out_path)


if __name__ == "__main__":
    main()