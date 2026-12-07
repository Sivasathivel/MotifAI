"""Tests for examples/customer_ops_url.py."""

import importlib.util
from pathlib import Path

EXAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples" / "customer_ops_url.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("customer_ops_url_example", EXAMPLE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_endpoint_normalization_without_scheme_and_chat_detection():
    example = _load_example()

    endpoint, api_style = example._normalize_endpoint("api.openai.com/v1")
    assert endpoint == "https://api.openai.com/v1/responses"
    assert api_style == "responses"

    endpoint, api_style = example._normalize_endpoint("https://api.openai.com/v1/chat/completions")
    assert endpoint == "https://api.openai.com/v1/chat/completions"
    assert api_style == "chat_completions"
