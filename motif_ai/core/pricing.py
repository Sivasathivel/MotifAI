"""What a model call cost, from a price the developer gives (never guessed, never fetched).

A price is USD per **million** tokens: ``{"input": 2.5, "output": 10.0}``, and optionally ``"cached_input"``
(tokens the provider served from its cache; default: the input price) and ``"cache_write"`` (tokens written to
it; default: the input price).  ``LLM(price=...)`` gives one to one model; the runtime's ``[prices."model"]``
configuration is the default for every LLM whose own price is not set (:func:`set_default_prices`), matched on
the model name the server answered with, else the one asked for, exact or by the longest prefix
(``"gpt-4o"`` prices ``"gpt-4o-2024-08-06"``).  Without a price there is no cost (``None``, not 0).

The result is an estimate from the token counts the provider reports; it is not a bill.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

PRICE_KEYS = ("input", "output", "cached_input", "cache_write")

#: names the providers use in ``meta`` for tokens read from / written to their cache
_READ = ("cache_read_input_tokens", "cache_read_tokens", "cached_tokens")
_WRITE = ("cache_creation_input_tokens", "cache_write_tokens")

_defaults: Dict[str, Dict[str, float]] = {}


def validate_price(price: Any, what: str = "price") -> Dict[str, float]:
    """``price`` as a clean dict, or ``ValueError`` saying what is wrong."""
    if not isinstance(price, Mapping):
        raise ValueError(f'{what} must be a table such as {{"input": 2.5, "output": 10.0}} (USD per million tokens)')
    unknown = sorted(set(price) - set(PRICE_KEYS))
    if unknown:
        raise ValueError(f"{what}: unknown key(s) {', '.join(map(str, unknown))}; use {', '.join(PRICE_KEYS)}")
    out: Dict[str, float] = {}
    for key in PRICE_KEYS:
        if key in price:
            value = price[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or value != value:
                raise ValueError(f"{what}: {key} must be a number of USD per million tokens, 0 or more")
            out[key] = float(value)
    for key in ("input", "output"):
        if key not in out:
            raise ValueError(f"{what}: {key} is needed (USD per million tokens)")
    return out


def cost_usd(price: Mapping[str, float], prompt_tokens: int, completion_tokens: int,
             meta: Optional[Mapping[str, Any]] = None) -> float:
    """The estimated cost of one call in USD.  ``prompt_tokens`` counts everything sent, cached or not (as the
    providers' adapters report it); cache reads and writes in ``meta`` are priced at their own rates."""
    meta = meta or {}
    read = next((int(meta[k]) for k in _READ if meta.get(k)), 0)
    write = next((int(meta[k]) for k in _WRITE if meta.get(k)), 0)
    plain = max(int(prompt_tokens) - read - write, 0)
    base = price["input"]
    total = (plain * base + read * price.get("cached_input", base) + write * price.get("cache_write", base)
             + int(completion_tokens) * price["output"])
    return round(total / 1_000_000, 8)


def lookup(table: Mapping[str, Mapping[str, float]], model: Optional[str]) -> Optional[Mapping[str, float]]:
    """The price of ``model`` in ``table``: the exact name, else the longest name it starts with."""
    if not model or not table:
        return None
    if model in table:
        return table[model]
    best = max((name for name in table if model.startswith(name)), key=len, default=None)
    return table[best] if best is not None else None


def set_default_prices(table: Optional[Mapping[str, Mapping[str, float]]]) -> None:
    """The prices every LLM without its own uses (the runtime sets them from ``[prices]``; ``None`` clears)."""
    global _defaults
    _defaults = {str(k): dict(v) for k, v in (table or {}).items()}


def default_price(model: Optional[str]) -> Optional[Mapping[str, float]]:
    return lookup(_defaults, model)
