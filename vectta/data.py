"""Ordered inputs and deterministic instance selection; no benchmark scoring."""
from __future__ import annotations

import base64
import csv
import io
import json
from pathlib import Path

from PIL import Image


def read_records(annotation: str):
    path = Path(annotation).expanduser()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        if path.suffix.lower() == ".jsonl":
            records = [json.loads(line) for line in handle if line.strip()]
        elif path.suffix.lower() == ".json":
            payload = json.load(handle)
            records = payload if isinstance(payload, list) else payload.get("data")
        elif path.suffix.lower() in {".tsv", ".csv"}:
            records = list(csv.DictReader(handle, delimiter="\t" if path.suffix.lower() == ".tsv" else ","))
        else:
            raise ValueError("Input must be JSON, JSONL, TSV, or CSV.")
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError("Input must contain an ordered list of record objects.")
    return records


def _present(value):
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in {"", "nan", "none", "null"}
    if isinstance(value, list):
        return bool(value) and all(_present(item) for item in value)
    return str(value).lower() != "nan"


def _image_value(record):
    for key in ("image_path", "image", "filename"):
        value = record.get(key)
        if _present(value):
            return value
    return None


def is_hallubench(dataset: str):
    name = "".join(char for char in dataset.lower() if char.isalnum())
    return name in {"hallubench", "hallusionbench"}


def has_visual_input(record):
    # An explicit text-only marker takes precedence over a placeholder image.
    marker = record.get("visual_input")
    if marker is not None and str(marker).strip().lower() in {"0", "0.0", "false", "no"}:
        return False
    return _image_value(record) is not None


def select_instances(records, n=1000, dataset=""):
    """Return (source_index, record) pairs in the paper's deterministic order.

    n counts independent image-question instances, not QEE entries. HalluBench
    uses all image-present records, regardless of n. Other datasets require at
    least n eligible records; missing inputs are reported rather than fabricated.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise ValueError("n must be a positive integer.")
    indexed = list(enumerate(records))
    if is_hallubench(dataset):
        selected = [(i, record) for i, record in indexed if has_visual_input(record)]
        if not selected:
            raise ValueError("HalluBench input contains no image-present instances.")
        return selected
    missing = [i for i, record in indexed if not has_visual_input(record)]
    if missing:
        raise ValueError(f"Image inputs are missing at source indices {missing[:5]}; provide image-present records.")
    if len(indexed) < n:
        raise ValueError(f"Requested n={n}, but only {len(indexed)} eligible instances are available.")
    stride = max(1, len(indexed) // n)
    return indexed[::stride][:n]


def build_question(record, fallback=None):
    question = next((str(record[key]).strip() for key in ("question", "prompt")
                     if _present(record.get(key))), fallback)
    if not question or not question.strip():
        raise ValueError("Each instance needs a question/prompt, or supply --question as a fallback.")
    if "Options:" not in question and "Choices:" not in question:
        choices = [f"{label}. {str(record[label]).strip()}" for label in "ABCDEFGH"
                   if _present(record.get(label))]
        if choices:
            question += "\nOptions:\n" + "\n".join(choices)
    return question.strip()


def load_image(record, annotation, image_root=None):
    value = _image_value(record)
    if value is None:
        raise ValueError("Every selected instance must contain an image.")
    if isinstance(value, list):
        if len(value) != 1:
            raise ValueError("VEC-TTA expects one image per instance.")
        value = value[0]
    value = str(value)
    candidates = []
    if image_root:
        candidates.append(Path(image_root).expanduser() / value)
    candidates.extend([Path(annotation).expanduser().resolve().parent / value, Path(value).expanduser()])
    for candidate in candidates:
        try:
            if candidate.is_file():
                with Image.open(candidate) as source:
                    return source.convert("RGB").copy()
        except OSError:
            pass
    try:
        payload = value.split(",", 1)[1] if value.startswith("data:image/") else value
        raw = base64.b64decode(payload, validate=True)
        with Image.open(io.BytesIO(raw)) as source:
            return source.convert("RGB").copy()
    except Exception as error:
        raise ValueError("Could not load the selected image from its path or base64 payload.") from error


def sample_id(record, source_index):
    for key in ("index", "id", "sample_id", "question_id", "image_id"):
        if _present(record.get(key)):
            return str(record[key])
    return str(source_index)
