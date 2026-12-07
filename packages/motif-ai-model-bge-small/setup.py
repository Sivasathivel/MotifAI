"""Refuses to build a package that is missing the model files."""

from pathlib import Path

from setuptools import setup

_REQUIRED = [
    "model_optimized.onnx",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "config.json",
]
_FILES = Path(__file__).parent / "motif_ai_model_bge_small" / "files"
_missing = [name for name in _REQUIRED if not (_FILES / name).is_file()]
if _missing:
    raise SystemExit(f"Model files missing: {_missing}. Run: python fetch_model.py")

setup()
