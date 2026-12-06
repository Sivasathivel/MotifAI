"""Model files for MotifAI memory: BAAI/bge-small-en-v1.5 (quantized ONNX).

The model is MIT licensed; see LICENSE and NOTICE in this distribution.
"""

from pathlib import Path

MODEL_ID = "BAAI/bge-small-en-v1.5"
SOURCE_REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"
SOURCE_REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
# Identifies the vector space; change it whenever the model files change.
MODEL_VERSION = "onnx-q-" + SOURCE_REVISION[:12]


def model_dir() -> Path:
    """Directory holding the ONNX model and tokenizer files."""
    return Path(__file__).parent / "files"
