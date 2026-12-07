# motif-ai-model-bge-small

The default embedding model for [MotifAI](https://github.com/Sivasathivel/MotifAI)
agent memory: `BAAI/bge-small-en-v1.5` (English, 384 dimensions), as quantized
ONNX. `motif-ai` installs it automatically; no download happens at runtime.

The model is MIT licensed (see `LICENSE` and `NOTICE`).

## Building

The model files are not committed to git.

```bash
python fetch_model.py      # download and verify
python -m build            # build the wheel and sdist
pip install .              # or install locally
```
