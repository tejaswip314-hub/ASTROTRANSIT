"""Configurable 1D CNN builder for ASTROTRANSIT.

Model construction only. No training, evaluation, or dataset generation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from astrotransit.config import load_config, load_yaml

SUPPORTED_N_BINS = (128, 256, 512)
SUPPORTED_N_CHANNELS = (1, 2)


class ModelConfigError(ValueError):
    """Raised when model configuration or input shape is invalid."""


def load_model_config(name_or_path: str | Path = "model") -> dict[str, Any]:
    """Load model config from config/ name or YAML path."""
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


def validate_model_config(config: dict[str, Any]) -> None:
    if not isinstance(config, dict):
        raise ModelConfigError("Model config must be a mapping.")
    conv_blocks = config.get("conv_blocks")
    if not isinstance(conv_blocks, list) or not conv_blocks:
        raise ModelConfigError("model.conv_blocks must be a non-empty list.")
    for i, block in enumerate(conv_blocks):
        if not isinstance(block, dict):
            raise ModelConfigError(f"conv_blocks[{i}] must be a mapping.")
        for key in ("filters", "kernel"):
            if key not in block:
                raise ModelConfigError(f"conv_blocks[{i}] missing required key {key!r}.")
            if int(block[key]) <= 0:
                raise ModelConfigError(f"conv_blocks[{i}].{key} must be > 0.")
        pool = block.get("pool")
        if pool is not None and int(pool) <= 0:
            raise ModelConfigError(f"conv_blocks[{i}].pool must be > 0 or null.")
    head = config.get("head", {})
    if not isinstance(head, dict):
        raise ModelConfigError("model.head must be a mapping.")
    units = int(head.get("units", 32))
    if units <= 0:
        raise ModelConfigError("model.head.units must be > 0.")
    dropout = float(head.get("dropout", 0.0))
    if not (0.0 <= dropout < 1.0):
        raise ModelConfigError("model.head.dropout must be in [0, 1).")
    output = config.get("output", {})
    if not isinstance(output, dict):
        raise ModelConfigError("model.output must be a mapping.")
    out_units = int(output.get("units", 1))
    activation = str(output.get("activation", "sigmoid")).lower()
    if out_units != 1:
        raise ModelConfigError("Binary CNN requires output.units == 1.")
    if activation != "sigmoid":
        raise ModelConfigError("Binary CNN requires output.activation == 'sigmoid'.")


def build_cnn_model(
    *,
    n_bins: int,
    n_channels: int,
    model_config: dict[str, Any] | str | Path = "model",
    learning_rate: float = 0.001,
    optimizer_name: str = "adam",
    loss: str = "binary_crossentropy",
    metrics: list[str] | None = None,
) -> Any:
    """Build and compile a 1D CNN for binary transit classification.

    Args:
        n_bins: Temporal/bin dimension (supported: 128, 256, 512).
        n_channels: Feature channels (1=flux_only, 2=flux_plus_coverage).
        model_config: Model config mapping, config name, or YAML path.
        learning_rate: Adam/optimizer learning rate.
        optimizer_name: Optimizer name (currently adam supported).
        loss: Loss name (binary_crossentropy).
        metrics: Keras metric names; defaults to accuracy + AUC.

    Returns:
        Compiled tf.keras.Model.
    """
    if int(n_bins) not in SUPPORTED_N_BINS:
        raise ModelConfigError(f"Unsupported n_bins={n_bins!r}; supported {SUPPORTED_N_BINS}")
    if int(n_channels) not in SUPPORTED_N_CHANNELS:
        raise ModelConfigError(
            f"Unsupported n_channels={n_channels!r}; supported {SUPPORTED_N_CHANNELS} "
            "(1=flux_only, 2=flux_plus_coverage)"
        )
    if float(learning_rate) <= 0:
        raise ModelConfigError("learning_rate must be > 0")
    if str(loss).lower() != "binary_crossentropy":
        raise ModelConfigError("Only binary_crossentropy loss is supported for binary output.")
    if str(optimizer_name).lower() != "adam":
        raise ModelConfigError("Only adam optimizer is currently supported.")

    cfg = load_model_config(model_config) if not isinstance(model_config, dict) else model_config
    validate_model_config(cfg)

    # Config may declare input_channels=1 as a default; actual channel count is
    # derived from the selected dataset representation and passed explicitly.
    cfg_channels = cfg.get("input_channels")
    if cfg_channels is not None and int(cfg_channels) not in SUPPORTED_N_CHANNELS:
        raise ModelConfigError(f"Config input_channels must be 1 or 2, got {cfg_channels!r}")

    try:
        import tensorflow as tf
    except Exception as exc:  # pragma: no cover - depends on environment
        raise ModelConfigError(
            "TensorFlow is required to build the CNN model. "
            "Install the project TensorFlow dependency before training."
        ) from exc

    inputs = tf.keras.Input(shape=(int(n_bins), int(n_channels)), name="light_curve")
    x = inputs
    conv_blocks = cfg["conv_blocks"]
    for i, block in enumerate(conv_blocks):
        x = tf.keras.layers.Conv1D(
            filters=int(block["filters"]),
            kernel_size=int(block["kernel"]),
            padding="same",
            activation="relu",
            name=f"conv1d_{i+1}",
        )(x)
        pool = block.get("pool")
        if pool is not None:
            x = tf.keras.layers.MaxPooling1D(pool_size=int(pool), name=f"maxpool_{i+1}")(x)

    # Use global average pooling for the final feature map.
    x = tf.keras.layers.GlobalAveragePooling1D(name="global_avg_pool")(x)

    head = cfg.get("head", {})
    x = tf.keras.layers.Dense(int(head.get("units", 32)), activation="relu", name="dense_head")(x)
    dropout = float(head.get("dropout", 0.0))
    if dropout > 0:
        x = tf.keras.layers.Dropout(dropout, name="dropout")(x)

    output_cfg = cfg.get("output", {})
    outputs = tf.keras.layers.Dense(
        int(output_cfg.get("units", 1)),
        activation=str(output_cfg.get("activation", "sigmoid")),
        name="transit_probability",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=str(cfg.get("name", "astrotransit")),
    )

    metric_objs: list[Any] = []
    for name in (metrics or ["accuracy", "AUC"]):
        if str(name).lower() == "auc":
            metric_objs.append(tf.keras.metrics.AUC(name="auc"))
        else:
            metric_objs.append(name)

    optimizer = tf.keras.optimizers.Adam(learning_rate=float(learning_rate))
    model.compile(optimizer=optimizer, loss=str(loss), metrics=metric_objs)
    return model
