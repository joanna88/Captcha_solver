import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from utils.create_dataset import get_captcha_image
from utils.train_prepare import CHARACTERS, encode_single_image, get_labels, one_hot_label


def test_one_hot_label_shape():
    encoded = one_hot_label("ABCDE")
    assert encoded.shape == (5, len(CHARACTERS))
    assert np.all(encoded.sum(axis=1) == 1)


def test_sparse_label_roundtrip(tmp_path):
    image_path = tmp_path / "ABCDE.png"
    get_captcha_image("ABCDE", image_path)
    _, encoded = encode_single_image(image_path, "ABCDE", label_encoding="sparse")
    decoded = get_labels(np.array(encoded), ax=None)
    assert decoded == "ABCDE"


def test_onehot_label_roundtrip(tmp_path):
    image_path = tmp_path / "ABCDE.png"
    get_captcha_image("ABCDE", image_path)
    _, encoded = encode_single_image(image_path, "ABCDE", label_encoding="onehot")
    decoded = get_labels(encoded, ax=1)
    assert decoded == "ABCDE"