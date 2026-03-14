from pathlib import Path

from utils.config import load_config
from utils.create_dataset import get_captcha_image, get_captcha_string


def test_get_captcha_string_length_and_charset():
    config = load_config()
    chars = set(config["captcha"]["characters"])
    value = get_captcha_string(5)
    assert len(value) == 5
    assert set(value).issubset(chars)


def test_get_captcha_image_creates_file(tmp_path):
    output_file = tmp_path / "ABCDE.png"
    get_captcha_image("ABCDE", output_file)
    assert output_file.exists()
    assert output_file.stat().st_size > 0