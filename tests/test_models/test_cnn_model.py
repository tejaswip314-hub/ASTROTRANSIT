from __future__ import annotations

import numpy as np
import pytest

from astrotransit.models.cnn import ModelConfigError, build_cnn_model


def _base_config() -> dict:
    return {
        "name": "astrotransit",
        "input_channels": 1,
        "conv_blocks": [
            {"filters": 8, "kernel": 5, "pool": 2},
            {"filters": 16, "kernel": 5, "pool": 2},
            {"filters": 32, "kernel": 3, "pool": None},
        ],
        "head": {"units": 16, "dropout": 0.1},
        "output": {"units": 1, "activation": "sigmoid"},
    }


@pytest.mark.parametrize(
    ("n_bins", "n_channels"),
    [(128, 1), (256, 1), (256, 2), (512, 2)],
)
def test_build_cnn_model_supported_shapes(n_bins: int, n_channels: int):
    tf = pytest.importorskip("tensorflow")
    model = build_cnn_model(n_bins=n_bins, n_channels=n_channels, model_config=_base_config())
    assert model.input_shape == (None, n_bins, n_channels)
    assert model.output_shape == (None, 1)
    x = np.zeros((4, n_bins, n_channels), dtype=np.float32)
    y = model.predict(x, verbose=0)
    assert y.shape == (4, 1)
    assert np.all((y >= 0.0) & (y <= 1.0))
    assert y.dtype == np.float32 or np.issubdtype(y.dtype, np.floating)
    tf.keras.backend.clear_session()


def test_build_cnn_model_rejects_invalid_shape():
    pytest.importorskip("tensorflow")
    with pytest.raises(ModelConfigError, match="Unsupported n_bins"):
        build_cnn_model(n_bins=64, n_channels=1, model_config=_base_config())
    with pytest.raises(ModelConfigError, match="Unsupported n_channels"):
        build_cnn_model(n_bins=128, n_channels=3, model_config=_base_config())


def test_build_cnn_model_rejects_invalid_config():
    pytest.importorskip("tensorflow")
    bad = _base_config()
    bad["output"]["activation"] = "softmax"
    with pytest.raises(ModelConfigError, match="sigmoid"):
        build_cnn_model(n_bins=128, n_channels=1, model_config=bad)
    bad2 = _base_config()
    bad2["conv_blocks"] = []
    with pytest.raises(ModelConfigError, match="conv_blocks"):
        build_cnn_model(n_bins=128, n_channels=1, model_config=bad2)


def test_build_cnn_model_uses_config_yaml():
    tf = pytest.importorskip("tensorflow")
    # real repo config should be loadable; channel count passed explicitly.
    model = build_cnn_model(n_bins=256, n_channels=2, model_config="model")
    assert model.input_shape == (None, 256, 2)
    assert model.output_shape == (None, 1)
    tf.keras.backend.clear_session()
