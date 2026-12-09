"""The model distribution (packages/motif-ai-model-bge-small): files, checksums, packaging, use."""
import hashlib
import importlib.util
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import motif_ai_model_bge_small as pkg
from motif_ai.core.embedding import FastEmbedEmbedder

PACKAGE = Path(__file__).resolve().parents[1] / "packages" / "motif-ai-model-bge-small"


def _fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_model", PACKAGE / "fetch_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_model_file_matches_its_pinned_checksum():
    fetch = _fetch_module()
    for name, expected in fetch.SHA256.items():
        path = pkg.model_dir() / name
        assert path.is_file(), f"{name} missing"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name


def test_the_source_is_pinned_and_the_version_follows_it():
    assert len(pkg.SOURCE_REVISION) == 40 and set(pkg.SOURCE_REVISION) <= set("0123456789abcdef")
    assert pkg.MODEL_VERSION == "onnx-q-" + pkg.SOURCE_REVISION[:12]
    assert pkg.MODEL_ID == "BAAI/bge-small-en-v1.5"


def test_the_license_files_name_the_model_and_its_license():
    notice = (PACKAGE / "NOTICE").read_text()
    assert "MIT" in notice and "BAAI/bge-small-en-v1.5" in notice and pkg.SOURCE_REVISION in notice
    assert "MIT" in (PACKAGE / "LICENSE").read_text()


def test_a_build_without_the_model_files_is_refused(tmp_path):
    copy = tmp_path / "pkg"
    shutil.copytree(PACKAGE, copy, ignore=shutil.ignore_patterns("files", "__pycache__", "*.egg-info"))
    (copy / "motif_ai_model_bge_small" / "files").mkdir()
    result = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w",
                             str(tmp_path / "out"), str(copy)], capture_output=True, text=True)
    assert result.returncode != 0 and "Model files missing" in (result.stderr + result.stdout)


def test_the_built_wheel_carries_the_model_and_the_licenses(tmp_path):
    build = tmp_path / "build"
    shutil.copytree(PACKAGE, build, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "build", "dist"))
    result = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w",
                             str(tmp_path / "out"), str(build)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]
    import zipfile
    wheel = next((tmp_path / "out").glob("*.whl"))
    names = zipfile.ZipFile(wheel).namelist()
    for name in ("model_optimized.onnx", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "config.json"):
        assert f"motif_ai_model_bge_small/files/{name}" in names, name
    assert any(n.endswith("licenses/LICENSE") for n in names)
    assert any(n.endswith("licenses/NOTICE") for n in names)
    assert wheel.stat().st_size < 90 * 1024 * 1024        # PyPI's default limit is 100 MB


def test_the_embedder_uses_the_packaged_model_and_reports_its_version():
    embedder = FastEmbedEmbedder()
    assert embedder.model_version == pkg.MODEL_VERSION and embedder.dimension == 384


def test_vectors_are_normalised_deterministic_and_meaningful():
    embedder = FastEmbedEmbedder()
    a, b, c = embedder.embed_documents([
        "My daughter is allergic to peanuts.",
        "Which foods must my child avoid?",
        "The quarterly tariff schedule was reviewed by the committee.",
    ])
    assert len(a) == 384
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-3)
    dot = lambda u, v: sum(x * y for x, y in zip(u, v))  # noqa: E731
    assert dot(a, b) > dot(a, c) + 0.1
    again = embedder.embed_documents(["My daughter is allergic to peanuts."])[0]
    assert dot(a, again) > 0.9999
