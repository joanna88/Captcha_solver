import argparse

import numpy as np
import pytest

from utils.create_dataset import get_captcha_image
from solver import get_prediction, input_file


class DummyModel:
    def predict(self, image, verbose=0):
        result = np.zeros((1, 5, 36), dtype=float)
        for position, index in enumerate([0, 1, 2, 3, 4]):  # indices of A-E in the character set
            result[0, position, index] = 1.0
        return result


def test_input_file_returns_path(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("ok", encoding="utf-8")
    result = input_file(file_path)
    assert result.exists()


def test_input_file_raises_for_missing_file(tmp_path):
    with pytest.raises(argparse.ArgumentTypeError):
        input_file(tmp_path / "missing.txt")


def test_get_prediction_returns_string(tmp_path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    raw_dir.mkdir()
    file_path = raw_dir / "ABCDE.png"
    get_captcha_image("ABCDE", file_path)

    prediction = get_prediction(DummyModel(), file_path, processed_dir, label_encoding="sparse")
    assert prediction == "ABCDE"