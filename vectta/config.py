from __future__ import annotations

import json
import os
from pathlib import Path


def _expand(value):
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def load_config(path: str):
    config = _expand(json.loads(Path(path).expanduser().read_text()))
    if "model" not in config:
        raise ValueError("Missing config field: model")
    model = config["model"]
    model_path = model.get("model_path", "")
    if not model_path or "$" in model_path:
        raise ValueError("Set the model-path environment variable referenced by model.model_path.")
    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_path}")
    # Reject stale or misspelled method options instead of silently ignoring them.
    optimizer_keys = {"learning_rate", "step_schedule", "num_steps", "batch_size", "weight_decay", "max_grad_norm"}
    allowed = {
        "qee": {"num_pairs", "question_max_new_tokens", "answer_max_new_tokens", "prior_probe_max_new_tokens", "temperature"},
        "iec": optimizer_keys | {"weak_ce_weight", "kl_weight"},
        "cec": optimizer_keys,
    }
    for section, keys in allowed.items():
        if section not in model:
            raise ValueError(f"Missing model config section: {section}")
        unknown = set(model[section]) - keys
        if unknown:
            raise ValueError(f"Unsupported {section} options: {sorted(unknown)}")
    return config
