"""Remote Core routing for Python model-provider calls."""
from __future__ import annotations

import pytest

from vaiibu.plumber.runtime import (
    BehaviorDefinitionError,
    _resolve_provider_base_url,
)


def test_remote_core_url_is_used_when_behavior_has_no_override(monkeypatch):
    monkeypatch.setenv("PLUMBER_CORE_URL", "https://plumber.internal.example/")
    assert _resolve_provider_base_url({"provider": "gemini"}) == "https://plumber.internal.example"


def test_behavior_base_url_overrides_global_core_url(monkeypatch):
    monkeypatch.setenv("PLUMBER_CORE_URL", "https://shared-core.internal")
    assert _resolve_provider_base_url({
        "provider": "ollama",
        "base_url": "http://provider-core:8080/",
    }) == "http://provider-core:8080"


def test_direct_provider_url_can_be_used_without_global_setting(monkeypatch):
    monkeypatch.delenv("PLUMBER_CORE_URL", raising=False)
    assert _resolve_provider_base_url({"base_url": "http://localhost:8080"}) == "http://localhost:8080"


@pytest.mark.parametrize("value", [
    "plumber.internal:8080",
    "ftp://plumber.internal",
    "https://plumber.internal/path?token=secret",
])
def test_invalid_provider_base_url_is_rejected(value, monkeypatch):
    monkeypatch.delenv("PLUMBER_CORE_URL", raising=False)
    with pytest.raises(BehaviorDefinitionError):
        _resolve_provider_base_url({"base_url": value})


def test_missing_remote_core_url_preserves_provider_default(monkeypatch):
    monkeypatch.delenv("PLUMBER_CORE_URL", raising=False)
    assert _resolve_provider_base_url({"provider": "gemini"}) is None
