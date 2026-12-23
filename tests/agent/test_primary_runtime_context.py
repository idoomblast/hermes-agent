"""Live context-window intent must survive a fallback round trip.

A pinned window is route-specific state. When the operator removes or edits the primary's pin
while the primary is live, or while a fallback is active, the next turn's restore must apply the
current effective window -- never reinstate the pre-edit snapshot value. A pending (deferred)
window resolves at restore, not during compression synchronization.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent


def _make_agent(*, provider="custom", base_url="https://primary.example/v1", model="primary-model",
                fallback_model=None, lmstudio_load=None):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.context_compressor.get_model_context_length", return_value=200_000),
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
        patch("hermes_cli.models_local.ensure_lmstudio_model_loaded",
              return_value=lmstudio_load),
    ):
        agent = AIAgent(
            api_key="test-key-12345678", base_url=base_url, provider=provider, model=model,
            quiet_mode=True, skip_context_files=True, skip_memory=True,
            fallback_model=fallback_model,
        )
        agent.client = MagicMock()
    return agent


def _cfg(agent, pin, *, route=None):
    identity = route or agent
    model = {"default": identity.model, "provider": identity.provider, "base_url": identity.base_url}
    if pin is not None:
        model["context_length"] = pin
    return {"model": model, "compression": {}}


def _primary_route(agent):
    return SimpleNamespace(
        model="primary-model", provider="custom", base_url="https://primary.example/v1",
    )


def _fake_fallback_client():
    client = MagicMock()
    client.api_key = "fallback-key-1234"
    client.base_url = "https://openrouter.ai/api/v1"
    return client


def _activate_fallback(agent):
    with patch("agent.auxiliary_client.resolve_provider_client",
               return_value=(_fake_fallback_client(), None)):
        assert agent._try_activate_fallback() is True


def _restore(agent):
    with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
        assert agent._restore_primary_runtime() is True


def _budgets(compressor):
    return (compressor.context_length, compressor.threshold_percent, compressor.threshold_tokens,
            compressor.tail_token_budget, compressor.max_summary_tokens)


@pytest.fixture(autouse=True)
def _no_real_metadata(monkeypatch):
    calls = []

    def _resolve(model, **kwargs):
        calls.append((model, kwargs.get("config_context_length")))
        if model == "primary-model":
            return 32_768
        return 64_000

    monkeypatch.setattr("agent.model_metadata.get_model_context_length", _resolve)
    return calls


def test_pin_removal_then_fallback_restore_keeps_the_resolved_window(monkeypatch):
    agent = _make_agent(fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"})
    from tui_gateway.session_compression import _apply_live_compression_config

    _apply_live_compression_config(agent, _cfg(agent, 200_000), context_changed=True)
    assert agent.context_compressor.context_length == 200_000

    calls = []
    monkeypatch.setattr("agent.model_metadata.get_model_context_length",
                        lambda model, **kw: calls.append(model) or 32_768)
    monkeypatch.setattr("agent.context_compressor.get_model_context_length", lambda *a, **k: 32_768)

    # Pin removed: sync invalidates the live window and must NOT probe metadata.
    _apply_live_compression_config(agent, _cfg(agent, None), context_changed=True)
    assert calls == []
    assert agent.context_compressor._resolved_context_length is None
    assert agent._primary_runtime["compressor_context_length"] is None

    # Deferred resolution of the live window.
    assert agent.context_compressor.context_length == 32_768
    expected = _budgets(agent.context_compressor)

    _activate_fallback(agent)
    _restore(agent)

    assert _budgets(agent.context_compressor) == expected


def test_pin_removal_pending_at_fallback_resolves_at_restore(monkeypatch):
    agent = _make_agent(fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"})
    from tui_gateway.session_compression import _apply_live_compression_config

    _apply_live_compression_config(agent, _cfg(agent, 200_000), context_changed=True)
    _apply_live_compression_config(agent, _cfg(agent, None), context_changed=True)

    # Window still pending (never resolved on the live primary before the fallback hop).
    assert agent.context_compressor._resolved_context_length is None
    _activate_fallback(agent)
    _restore(agent)

    assert agent.context_compressor.context_length == 32_768
    assert agent.context_compressor._config_context_length is None
    assert agent._config_context_length is None


def test_primary_pin_edit_while_fallback_active_applies_on_restore():
    agent = _make_agent(fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"})
    from tui_gateway.session_compression import _apply_live_compression_config

    _apply_live_compression_config(agent, _cfg(agent, 200_000), context_changed=True)
    _activate_fallback(agent)
    fallback_window = agent.context_compressor.context_length

    # Operator reduces the primary's pin while the fallback is running.
    _apply_live_compression_config(
        agent, _cfg(agent, 100_000, route=_primary_route(agent)), context_changed=True)
    assert agent.context_compressor.context_length == fallback_window  # fallback untouched
    assert agent._primary_runtime["config_context_length"] == 100_000
    assert agent._primary_runtime["compressor_context_length"] == 100_000

    _restore(agent)
    assert agent.context_compressor.context_length == 100_000
    assert agent._config_context_length == 100_000


def test_lmstudio_transition_preserves_the_verified_effective_ceiling(monkeypatch):
    from hermes_cli.models_local import LMStudioLoadResult
    agent = _make_agent(
        provider="lmstudio", base_url="http://127.0.0.1:1234/v1", model="qwen-local",
        fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
        lmstudio_load=LMStudioLoadResult(32_768),
    )
    from tui_gateway.session_compression import _apply_live_compression_config

    monkeypatch.setattr("hermes_cli.models_local.probe_lmstudio_loaded_context", lambda **kw: 32_768)
    cfg = {"model": {"default": "qwen-local", "provider": "lmstudio",
                     "base_url": "http://127.0.0.1:1234/v1", "context_length": 131_072},
           "compression": {}}
    _apply_live_compression_config(agent, cfg, context_changed=True)
    assert agent._config_context_length == 131_072
    assert agent.context_compressor._config_context_length == 32_768
    assert agent.context_compressor.context_length == 32_768
    assert agent._primary_runtime["config_context_length"] == 131_072
    assert agent._primary_runtime["compressor_config_context_length"] == 32_768
    assert agent._primary_runtime["compressor_context_length"] == 32_768

    _activate_fallback(agent)
    _restore(agent)

    assert agent._config_context_length == 131_072
    assert agent.context_compressor._config_context_length == 32_768
    assert agent.context_compressor.context_length == 32_768

    # Verification unavailable later: can reduce, never increase.
    monkeypatch.setattr("hermes_cli.models_local.probe_lmstudio_loaded_context", lambda **kw: None)
    edited = {"model": {"default": "qwen-local", "provider": "lmstudio",
                        "base_url": "http://127.0.0.1:1234/v1", "context_length": 262_144},
              "compression": {}}
    _apply_live_compression_config(agent, edited, context_changed=True)
    assert agent.context_compressor.context_length == 32_768
    assert agent.context_compressor._config_context_length == 32_768


def test_compression_only_edit_keeps_a_pending_window_without_probing(monkeypatch):
    agent = _make_agent()
    from tui_gateway.session_compression import _apply_live_compression_config

    _apply_live_compression_config(agent, _cfg(agent, 200_000), context_changed=True)
    _apply_live_compression_config(agent, _cfg(agent, None), context_changed=True)
    assert agent._primary_runtime["compressor_context_length"] is None

    calls = []
    monkeypatch.setattr("agent.model_metadata.get_model_context_length",
                        lambda model, **kw: calls.append(model) or 32_768)
    _apply_live_compression_config(agent, _cfg(agent, None), context_changed=False)
    assert calls == []
    assert agent.context_compressor._resolved_context_length is None
    assert agent._primary_runtime["compressor_context_length"] is None
    assert agent._primary_runtime["compressor_config_threshold_percent"] == 0.5
