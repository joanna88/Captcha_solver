import pytest

from utils.create_dataset import get_captcha_image
from utils.prepare_dataset import preprocess_image


def test_preprocess_image_creates_output(tmp_path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    file_path = raw_dir / "ABCDE.png"
    get_captcha_image("ABCDE", file_path)

    output = preprocess_image(file_path, processed_dir)
    assert output.exists()
    assert output.name == "ABCDE.png"


def test_preprocess_image_raises_for_missing_file(tmp_path):
    with pytest.raises(ValueError):
        preprocess_image(tmp_path / "missing.png", tmp_path / "processed")