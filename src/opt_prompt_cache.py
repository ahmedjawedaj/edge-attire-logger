"""OPT-03 prep: persistent prompt-cache request helpers.

Builds llama.cpp-style request bodies for cache-on trials without changing B0
request validation. B0 still requires cache_prompt=false via config.validate_request.
"""
from __future__ import annotations

from typing import Any


B0_MAX_TOKENS = 4096


def build_b0_request(*, prompt: str, image_b64: str | None = None) -> dict[str, Any]:
    """B0 baseline request shape: cache explicitly off."""
    body: dict[str, Any] = {
        "prompt": prompt,
        "cache_prompt": False,
        "max_tokens": B0_MAX_TOKENS,
    }
    if image_b64 is not None:
        body["image_data"] = [{"data": image_b64, "id": 1}]
    return body


def build_opt03_cached_request(
    *,
    prompt: str,
    image_b64: str | None = None,
    reuse_cache: bool = True,
) -> dict[str, Any]:
    """OPT-03 trial request: allow prompt cache on a persistent server.

    Still single-turn content; does not enable chat-history reuse.
    """
    body: dict[str, Any] = {
        "prompt": prompt,
        "cache_prompt": bool(reuse_cache),
        "max_tokens": B0_MAX_TOKENS,
        "opt_experiment": "OPT-03",
        "claim_level": "scaffold_not_vs_b0",
    }
    if image_b64 is not None:
        body["image_data"] = [{"data": image_b64, "id": 1}]
    return body


def cache_settings_from_config(runtime: dict[str, Any]) -> dict[str, Any]:
    """Summarize runtime cache knobs for logs / dashboard."""
    return {
        "prompt_cache": bool(runtime.get("prompt_cache")),
        "image_feature_reuse": bool(runtime.get("image_feature_reuse")),
        "chat_history_reuse": bool(runtime.get("chat_history_reuse")),
        "lifecycle_policy": runtime.get("lifecycle_policy"),
    }
