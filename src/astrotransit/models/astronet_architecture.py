"""ASTROTRANSIT-owned AstroNet-inspired dual-branch CNN architecture.

This module is an original ASTROTRANSIT implementation inspired by the
original AstroNet local/global architecture (see
https://github.com/google-research/exoplanet-ml). It is not an exact
reproduction of AstroNet, and it does not import, load, or depend on any
external package, external configuration, or external checkpoint weights.
Models built here always start from fresh Keras initialisation.

The approved architecture contract (fixed; see
``config/astronet_inspired_model.yaml``) is:

- Inputs ``global_view`` ``(2001, 1)`` and ``local_view`` ``(201, 1)``.
- Global branch: 5 blocks of 2 Conv1D (filters 16/32/64/128/256, kernel 5,
  same padding, ReLU) each followed by MaxPooling1D(pool 5, stride 2, valid).
- Local branch: 2 blocks of 2 Conv1D (filters 16/32, kernel 5, same padding,
  ReLU) each followed by MaxPooling1D(pool 7, stride 2, valid).
- Flatten each branch; Concatenate global features before local features.
- Four Dense(512, ReLU) hidden layers; dropout rate 0.0 (no dropout layer).
- One sigmoid binary output. Expected parameter count: 9,940,193.

Any configuration deviating from this contract fails validation explicitly
with :class:`AstronetArchitectureConfigError` rather than silently building
a different model.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from astrotransit.config import load_config, load_yaml

DEFAULT_CONFIG_NAME = "astronet_inspired_model"
MODEL_NAME = "astrotransit_astronet_inspired_two_branch"
ORIGINAL_REFERENCE = "https://github.com/google-research/exoplanet-ml"

GLOBAL_INPUT_NAME = "global_view"
LOCAL_INPUT_NAME = "local_view"
GLOBAL_LENGTH = 2001
LOCAL_LENGTH = 201
EXPECTED_PARAMETER_COUNT = 9_940_193

_BRANCH_INPUT_NAMES = (GLOBAL_INPUT_NAME, LOCAL_INPUT_NAME)
# Per-branch values that distinguish the two approved branches.
_BRANCH_SPECIFIC = {
    GLOBAL_INPUT_NAME: {"cnn_num_blocks": 5, "pool_size": 5},
    LOCAL_INPUT_NAME: {"cnn_num_blocks": 2, "pool_size": 7},
}
# Values shared by both approved branches.
_BRANCH_COMMON: dict[str, Any] = {
    "cnn_block_size": 2,
    "cnn_initial_num_filters": 16,
    "cnn_kernel_size": 5,
    "convolution_padding": "same",
    "pool_strides": 2,
    "pool_padding": "valid",
}
_BRANCH_KEYS = set(_BRANCH_COMMON) | {"cnn_num_blocks", "cnn_block_filter_factor", "pool_size"}


class AstronetArchitectureConfigError(ValueError):
    """Raised when the dual-branch architecture configuration is invalid."""


def load_dual_branch_config(
    name_or_path: str | Path = DEFAULT_CONFIG_NAME,
) -> dict[str, Any]:
    """Load a named ASTROTRANSIT dual-branch config or an explicit YAML path."""
    if isinstance(name_or_path, Path) or (
        isinstance(name_or_path, str)
        and (
            name_or_path.endswith((".yaml", ".yml"))
            or "/" in name_or_path
            or "\\" in name_or_path
        )
    ):
        return load_yaml(Path(name_or_path))
    return load_config(str(name_or_path))


def _as_int(value: Any, context: str) -> int:
    if isinstance(value, bool):
        raise AstronetArchitectureConfigError(f"{context} must be an integer, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise AstronetArchitectureConfigError(
            f"{context} must be an integer, got {value!r}"
        ) from exc


def _as_float(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise AstronetArchitectureConfigError(f"{context} must be numeric, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise AstronetArchitectureConfigError(
            f"{context} must be numeric, got {value!r}"
        ) from exc


def _require_mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AstronetArchitectureConfigError(f"{context} must be a mapping")
    return value


def _check_keys(mapping: Mapping[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise AstronetArchitectureConfigError(
            f"{context} has unsupported keys {unknown}; allowed keys are {sorted(allowed)}"
        )


def _expect_exact(mapping: Mapping[str, Any], key: str, expected: Any, context: str) -> None:
    if key not in mapping:
        raise AstronetArchitectureConfigError(f"{context} is missing required key {key!r}")
    actual = mapping[key]
    if isinstance(expected, int):
        actual_value: Any = _as_int(actual, f"{context}.{key}")
    elif isinstance(expected, float):
        actual_value = _as_float(actual, f"{context}.{key}")
    elif isinstance(expected, str):
        actual_value = str(actual).lower()
    else:  # pragma: no cover - defensive, expectations are int/float/str only
        actual_value = actual
    if actual_value != expected:
        raise AstronetArchitectureConfigError(
            f"{context}.{key} must be {expected!r} for the approved architecture "
            f"contract, got {actual!r}"
        )


def validate_dual_branch_config(config: Mapping[str, Any]) -> None:
    """Validate ``config`` against the fixed approved architecture contract.

    Raises:
        AstronetArchitectureConfigError: on any missing, unknown, or
            contract-incompatible setting.
    """
    cfg = _require_mapping(config, "model config")
    _check_keys(
        cfg,
        {"name", "inputs", "branches", "concat_order", "head", "output",
         "original_reference"},
        "model config",
    )

    # --- Inputs -------------------------------------------------------------
    inputs = _require_mapping(cfg.get("inputs"), "model.inputs")
    _check_keys(inputs, set(_BRANCH_INPUT_NAMES), "model.inputs")
    expected_lengths = {GLOBAL_INPUT_NAME: GLOBAL_LENGTH, LOCAL_INPUT_NAME: LOCAL_LENGTH}
    for input_name in _BRANCH_INPUT_NAMES:
        spec = _require_mapping(inputs.get(input_name), f"model.inputs.{input_name}")
        _check_keys(spec, {"length", "channels"}, f"model.inputs.{input_name}")
        _expect_exact(spec, "length", expected_lengths[input_name],
                      f"model.inputs.{input_name}")
        _expect_exact(spec, "channels", 1, f"model.inputs.{input_name}")

    # --- Branches -----------------------------------------------------------
    branches = _require_mapping(cfg.get("branches"), "model.branches")
    _check_keys(branches, set(_BRANCH_INPUT_NAMES), "model.branches")
    for branch_name in _BRANCH_INPUT_NAMES:
        ctx = f"model.branches.{branch_name}"
        branch = _require_mapping(branches.get(branch_name), ctx)
        _check_keys(branch, _BRANCH_KEYS, ctx)
        for key, expected in _BRANCH_COMMON.items():
            _expect_exact(branch, key, expected, ctx)
        for key, expected in _BRANCH_SPECIFIC[branch_name].items():
            _expect_exact(branch, key, expected, ctx)
        _expect_exact(branch, "cnn_block_filter_factor", 2.0, ctx)

    # --- Concatenation order ------------------------------------------------
    if "concat_order" not in cfg:
        raise AstronetArchitectureConfigError(
            "model config is missing required key 'concat_order'"
        )
    if list(cfg["concat_order"]) != [GLOBAL_INPUT_NAME, LOCAL_INPUT_NAME]:
        raise AstronetArchitectureConfigError(
            "model.concat_order must be ['global_view', 'local_view'] "
            "(global features before local features)"
        )

    # --- Head ---------------------------------------------------------------
    head = _require_mapping(cfg.get("head"), "model.head")
    _check_keys(
        head,
        {"num_pre_logits_hidden_layers", "pre_logits_hidden_layer_size",
         "pre_logits_dropout_rate"},
        "model.head",
    )
    _expect_exact(head, "num_pre_logits_hidden_layers", 4, "model.head")
    _expect_exact(head, "pre_logits_hidden_layer_size", 512, "model.head")
    # The approved contract fixes dropout at 0.0 (no dropout layer).
    _expect_exact(head, "pre_logits_dropout_rate", 0.0, "model.head")

    # --- Output -------------------------------------------------------------
    output = _require_mapping(cfg.get("output"), "model.output")
    _check_keys(output, {"units", "activation"}, "model.output")
    _expect_exact(output, "units", 1, "model.output")
    _expect_exact(output, "activation", "sigmoid", "model.output")


def _build_branch(
    tf: Any, inputs: Any, branch_config: Mapping[str, Any], branch_name: str
) -> Any:
    """Build one convolutional branch: blocks of convolutions + pooling."""
    blocks = int(branch_config["cnn_num_blocks"])
    convs_per_block = int(branch_config["cnn_block_size"])
    first_filters = int(branch_config["cnn_initial_num_filters"])
    growth = float(branch_config["cnn_block_filter_factor"])
    kernel = int(branch_config["cnn_kernel_size"])
    conv_padding = str(branch_config["convolution_padding"]).lower()
    pool_size = int(branch_config["pool_size"])
    pool_stride = int(branch_config["pool_strides"])
    pool_padding = str(branch_config["pool_padding"]).lower()

    net = inputs
    for block_idx in range(blocks):
        filters = int(first_filters * growth**block_idx)
        for conv_idx in range(convs_per_block):
            net = tf.keras.layers.Conv1D(
                filters=filters,
                kernel_size=kernel,
                padding=conv_padding,
                activation="relu",
                name=f"{branch_name}_block_{block_idx + 1}_conv_{conv_idx + 1}",
            )(net)
        net = tf.keras.layers.MaxPooling1D(
            pool_size=pool_size,
            strides=pool_stride,
            padding=pool_padding,
            name=f"{branch_name}_block_{block_idx + 1}_pool",
        )(net)
    return tf.keras.layers.Flatten(name=f"{branch_name}_flatten")(net)


def build_dual_branch_cnn(
    model_config: Mapping[str, Any] | str | Path = DEFAULT_CONFIG_NAME,
    *,
    learning_rate: float = 2e-4,
    optimizer_name: str = "adam",
    loss: str = "binary_crossentropy",
    metrics: list[Any] | None = None,
) -> Any:
    """Build and compile the ASTROTRANSIT AstroNet-inspired dual-branch CNN.

    Weights are freshly initialised by Keras on every call; nothing is
    loaded from disk. The returned model has inputs ``global_view``
    ``(2001, 1)`` and ``local_view`` ``(201, 1)``, one sigmoid output, and
    exactly :data:`EXPECTED_PARAMETER_COUNT` parameters.

    Raises:
        AstronetArchitectureConfigError: if the configuration, learning
            rate, optimizer, or loss is incompatible with the contract.
    """
    config = (
        dict(model_config)
        if isinstance(model_config, Mapping)
        else load_dual_branch_config(model_config)
    )
    validate_dual_branch_config(config)

    if isinstance(learning_rate, bool) or float(learning_rate) <= 0:
        raise AstronetArchitectureConfigError("learning_rate must be > 0")
    if str(optimizer_name).lower() != "adam":
        raise AstronetArchitectureConfigError("Only the Adam optimizer is supported")
    if str(loss).lower() != "binary_crossentropy":
        raise AstronetArchitectureConfigError(
            "Only binary_crossentropy loss is supported for the binary output"
        )

    try:
        import tensorflow as tf
    except Exception as exc:  # pragma: no cover - depends on environment
        raise AstronetArchitectureConfigError(
            "TensorFlow is required to build the dual-branch CNN. "
            "Install the project TensorFlow dependency before training."
        ) from exc

    branches = config["branches"]
    global_input = tf.keras.Input(shape=(GLOBAL_LENGTH, 1), name=GLOBAL_INPUT_NAME)
    local_input = tf.keras.Input(shape=(LOCAL_LENGTH, 1), name=LOCAL_INPUT_NAME)

    global_features = _build_branch(
        tf, global_input, branches[GLOBAL_INPUT_NAME], GLOBAL_INPUT_NAME
    )
    local_features = _build_branch(
        tf, local_input, branches[LOCAL_INPUT_NAME], LOCAL_INPUT_NAME
    )

    net = tf.keras.layers.Concatenate(axis=1, name="pre_logits_concat")(
        [global_features, local_features]
    )

    head = config["head"]
    hidden_units = int(head["pre_logits_hidden_layer_size"])
    hidden_layers = int(head["num_pre_logits_hidden_layers"])
    dropout_rate = float(head["pre_logits_dropout_rate"])
    for layer_idx in range(hidden_layers):
        net = tf.keras.layers.Dense(
            units=hidden_units,
            activation="relu",
            name=f"pre_logits_hidden_fully_connected_{layer_idx + 1}",
        )(net)
        if dropout_rate > 0:  # unreachable under the fixed contract (rate 0.0)
            net = tf.keras.layers.Dropout(
                dropout_rate,
                name=f"pre_logits_dropout_{layer_idx + 1}",
            )(net)

    logits = tf.keras.layers.Dense(1, name="logits")(net)
    predictions = tf.keras.layers.Activation("sigmoid", name="predictions")(logits)

    model = tf.keras.Model(
        inputs={GLOBAL_INPUT_NAME: global_input, LOCAL_INPUT_NAME: local_input},
        outputs=predictions,
        name=str(config.get("name", MODEL_NAME)),
    )

    metric_objects: list[Any] = (
        list(metrics)
        if metrics is not None
        else [
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(learning_rate)),
        loss=tf.keras.losses.BinaryCrossentropy(name="binary_crossentropy"),
        metrics=metric_objects,
    )

    actual_params = int(model.count_params())
    if actual_params != EXPECTED_PARAMETER_COUNT:
        raise AstronetArchitectureConfigError(
            f"built model has {actual_params} parameters, expected "
            f"{EXPECTED_PARAMETER_COUNT} for the approved architecture contract"
        )
    return model


# Descriptive alias: this is the ASTROTRANSIT AstroNet-inspired builder.
build_astronet_inspired_cnn = build_dual_branch_cnn

__all__ = [
    "DEFAULT_CONFIG_NAME",
    "EXPECTED_PARAMETER_COUNT",
    "GLOBAL_INPUT_NAME",
    "GLOBAL_LENGTH",
    "LOCAL_INPUT_NAME",
    "LOCAL_LENGTH",
    "MODEL_NAME",
    "ORIGINAL_REFERENCE",
    "AstronetArchitectureConfigError",
    "build_astronet_inspired_cnn",
    "build_dual_branch_cnn",
    "load_dual_branch_config",
    "validate_dual_branch_config",
]
