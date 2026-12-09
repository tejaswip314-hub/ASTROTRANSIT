"""Tests for the ASTROTRANSIT-owned AstroNet-inspired dual-branch CNN.

Phase 20: the architecture is built entirely by
``astrotransit.models.astronet_architecture`` from
``config/astronet_inspired_model.yaml`` -- no external package, external
configuration, or external checkpoint is involved.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from astrotransit.models.astronet_architecture import (
    EXPECTED_PARAMETER_COUNT,
    AstronetArchitectureConfigError,
    build_dual_branch_cnn,
    load_dual_branch_config,
    validate_dual_branch_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config" / "astronet_inspired_model.yaml"


def _valid_config() -> dict:
    return load_dual_branch_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def model():
    tf = pytest.importorskip("tensorflow")
    built = build_dual_branch_cnn(_valid_config(), learning_rate=2e-4)
    yield built
    tf.keras.backend.clear_session()


def test_repo_config_loads_and_validates():
    config = _valid_config()
    validate_dual_branch_config(config)  # must not raise
    assert config["name"] == "astrotransit_astronet_inspired_two_branch"
    # Named config resolves to the same ASTROTRANSIT-owned file.
    assert load_dual_branch_config("astronet_inspired_model")["name"] == config["name"]
    assert config["original_reference"]["repository"] == (
        "https://github.com/google-research/exoplanet-ml"
    )
    assert config["original_reference"]["exact_reproduction"] is False


def test_input_names_shapes_and_output(model):
    assert [i.name for i in model.inputs] == ["global_view", "local_view"]
    shapes = {i.name: tuple(i.shape) for i in model.inputs}
    assert shapes["global_view"] == (None, 2001, 1)
    assert shapes["local_view"] == (None, 201, 1)
    assert tuple(model.output.shape) == (None, 1)
    assert model.get_layer("predictions") is model.layers[-1]
    assert model.output._keras_history.operation.name == "predictions"


def test_output_prediction_range(model):
    x_global = np.zeros((2, 2001, 1), dtype=np.float32)
    x_local = np.zeros((2, 201, 1), dtype=np.float32)
    y = model.predict(
        {"global_view": x_global, "local_view": x_local}, verbose=0
    )
    assert y.shape == (2, 1)
    assert np.all((y >= 0.0) & (y <= 1.0))


def test_parameter_count_exact(model):
    assert EXPECTED_PARAMETER_COUNT == 9_940_193
    assert int(model.count_params()) == 9_940_193


def _layers_by_prefix(model, prefix: str):
    return [layer for layer in model.layers if layer.name.startswith(prefix)]


def test_branch_architecture(model):
    global_convs = [
        layer
        for layer in model.layers
        if layer.name.startswith("global_view_block_") and "_conv_" in layer.name
    ]
    local_convs = [
        layer
        for layer in model.layers
        if layer.name.startswith("local_view_block_") and "_conv_" in layer.name
    ]
    assert [layer.filters for layer in global_convs] == [
        16, 16, 32, 32, 64, 64, 128, 128, 256, 256,
    ]
    assert [layer.filters for layer in local_convs] == [16, 16, 32, 32]
    for conv in global_convs + local_convs:
        cfg = conv.get_config()
        assert tuple(cfg["kernel_size"]) == (5,)
        assert cfg["padding"] == "same"
        assert cfg["activation"] == "relu"

    global_pools = [
        layer
        for layer in _layers_by_prefix(model, "global_view_block_")
        if layer.name.endswith("_pool")
    ]
    local_pools = [
        layer
        for layer in _layers_by_prefix(model, "local_view_block_")
        if layer.name.endswith("_pool")
    ]
    def _pair(value) -> tuple:
        return (value,) if isinstance(value, int) else tuple(value)

    assert [_pair(layer.pool_size) for layer in global_pools] == [(5,)] * 5
    assert [_pair(layer.pool_size) for layer in local_pools] == [(7,)] * 2
    for pool in global_pools + local_pools:
        cfg = pool.get_config()
        assert _pair(cfg["strides"]) == (2,)
        assert cfg["padding"] == "valid"

    # Flattened branch widths: global 59*256, local 46*32.
    assert tuple(model.get_layer("global_view_flatten").output.shape) == (None, 15104)
    assert tuple(model.get_layer("local_view_flatten").output.shape) == (None, 1472)


def test_concat_order_global_before_local(model):
    concat = model.get_layer("pre_logits_concat")
    assert tuple(concat.output.shape) == (None, 16576)
    node = concat._inbound_nodes[0]  # Keras 3 functional node
    producers = [
        tensor._keras_history.operation.name for tensor in node.input_tensors
    ]
    assert producers == ["global_view_flatten", "local_view_flatten"]


def test_head_and_output_layers(model):
    hidden = [
        model.get_layer(f"pre_logits_hidden_fully_connected_{i}") for i in range(1, 5)
    ]
    assert [layer.units for layer in hidden] == [512, 512, 512, 512]
    for layer in hidden:
        assert layer.get_config()["activation"] == "relu"
    # Approved contract fixes dropout at 0.0: no Dropout layers are built.
    assert not any(type(layer).__name__ == "Dropout" for layer in model.layers)
    logits = model.get_layer("logits")
    assert logits.units == 1
    predictions = model.get_layer("predictions")
    assert predictions.get_config()["activation"] == "sigmoid"


def _set_nested(config: dict, path: tuple[str, ...], value) -> dict:
    mutated = copy.deepcopy(config)
    target: dict = mutated
    for key in path[:-1]:
        target = target[key]
    if value is _DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return mutated


class _Delete:
    pass


_DELETE = _Delete()

_INVALID_CASES = [
    (("inputs", "global_view", "length"), 1000),
    (("inputs", "global_view", "channels"), 3),
    (("inputs", "local_view", "length"), 2001),
    (("branches", "global_view", "cnn_num_blocks"), 4),
    (("branches", "local_view", "cnn_num_blocks"), 5),
    (("branches", "global_view", "cnn_block_size"), 3),
    (("branches", "global_view", "cnn_initial_num_filters"), 32),
    (("branches", "local_view", "cnn_block_filter_factor"), 3),
    (("branches", "global_view", "cnn_kernel_size"), 3),
    (("branches", "local_view", "convolution_padding"), "valid"),
    (("branches", "global_view", "pool_size"), 7),
    (("branches", "local_view", "pool_size"), 5),
    (("branches", "global_view", "pool_strides"), 1),
    (("branches", "local_view", "pool_padding"), "same"),
    (("concat_order",), ["local_view", "global_view"]),
    (("head", "num_pre_logits_hidden_layers"), 3),
    (("head", "pre_logits_hidden_layer_size"), 256),
    (("head", "pre_logits_dropout_rate"), 0.5),
    (("output", "units"), 2),
    (("output", "activation"), "softmax"),
    (("branches", "global_view", "pool_size"), _DELETE),
    (("branches",), _DELETE),
    (("head", "bogus_key"), 1),
    (("branches", "global_view", "bogus_key"), 1),
]


@pytest.mark.parametrize(("path", "value"), _INVALID_CASES)
def test_config_validation_rejects_incompatible_settings(path, value):
    mutated = _set_nested(_valid_config(), path, value)
    with pytest.raises(AstronetArchitectureConfigError):
        validate_dual_branch_config(mutated)


def test_config_validation_rejects_non_mapping():
    with pytest.raises(AstronetArchitectureConfigError):
        validate_dual_branch_config(["not", "a", "mapping"])  # type: ignore[arg-type]


def test_builder_rejects_incompatible_training_settings():
    tf = pytest.importorskip("tensorflow")
    config = _valid_config()
    with pytest.raises(AstronetArchitectureConfigError, match="learning_rate"):
        build_dual_branch_cnn(config, learning_rate=0.0)
    with pytest.raises(AstronetArchitectureConfigError, match="Adam"):
        build_dual_branch_cnn(config, optimizer_name="sgd")
    with pytest.raises(AstronetArchitectureConfigError, match="binary_crossentropy"):
        build_dual_branch_cnn(config, loss="categorical_crossentropy")
    tf.keras.backend.clear_session()


def test_builder_rejects_invalid_config_without_building():
    pytest.importorskip("tensorflow")
    bad = _set_nested(_valid_config(), ("head", "pre_logits_hidden_layer_size"), 128)
    with pytest.raises(AstronetArchitectureConfigError, match="512"):
        build_dual_branch_cnn(bad)


def test_builder_fresh_weights_deterministic_under_seed():
    tf = pytest.importorskip("tensorflow")
    import hashlib

    def fingerprint() -> str:
        tf.keras.utils.set_random_seed(123)
        built = build_dual_branch_cnn(_valid_config(), learning_rate=2e-4)
        digest = hashlib.sha256()
        for weight in built.get_weights():
            digest.update(np.asarray(weight).tobytes())
        tf.keras.backend.clear_session()
        return digest.hexdigest()

    first = fingerprint()
    second = fingerprint()
    assert first == second  # fresh Keras init, reproducible under the same seed
