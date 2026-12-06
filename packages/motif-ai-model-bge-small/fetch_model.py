#!/usr/bin/env python3
"""Download the model files into the package before it is built.

The files come from a fixed revision and are verified by SHA-256.  They are not
committed to git.  No Hugging Face token is sent.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motif_ai_model_bge_small import SOURCE_REPO, SOURCE_REVISION, model_dir  # noqa: E402

SHA256 = {
    "model_optimized.onnx": "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53",
    "special_tokens_map.json": "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
    "config.json": "13582bcf2effc85b7bf3d3f5532e686bc1c9ce86bb009d10f0ec33cbe92299dd",
}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    target = model_dir()
    target.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = target / name
        if path.exists() and _digest(path) == expected:
            print(f"ok       {name}")
            continue
        url = f"https://huggingface.co/{SOURCE_REPO}/resolve/{SOURCE_REVISION}/{name}"
        partial = path.with_name(name + ".part")
        urllib.request.urlretrieve(url, partial)
        actual = _digest(partial)
        if actual != expected:
            partial.unlink()
            sys.exit(f"Checksum mismatch for {name}: got {actual}")
        partial.replace(path)
        print(f"fetched  {name}")


if __name__ == "__main__":
    main()
