"""TUI reference admission must use the live compressor's effective window.

A configured LM Studio pin is clamped by the verified loaded window; a reference payload above
50% of the verified window must be refused even when it stays below 50% of the raw pin. While a
fallback is active, admission uses the smaller of the live fallback window and the saved
primary's ceiling.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from agent.context_compressor import ContextCompressor
from tui_gateway import server


class _ReachedTurn(Exception):
    def __init__(self, prompt):
        super().__init__("reached turn")
        self.prompt = prompt


def _compressor(context_length=None, *, config_context_length=None):
    compressor = ContextCompressor(
        model="qwen-local", base_url="http://127.0.0.1:1234/v1", provider="lmstudio",
        config_context_length=config_context_length, quiet_mode=True,
    )
    if context_length is not None:
        compressor.context_length = context_length
    return compressor


def _agent(compressor=None, *, provider="lmstudio", model="qwen-local",
           base_url="http://127.0.0.1:1234/v1", pin=131_072, fallback=False, primary=None):
    return SimpleNamespace(
        model=model, provider=provider, base_url=base_url, api_key="", platform="tui",
        daybreak=False, _config_context_length=pin, _fallback_activated=fallback,
        _primary_runtime=primary,
        context_compressor=compressor if compressor is not None else _compressor(32_768, config_context_length=32_768),
    )


def _run_prepare(monkeypatch, tmp_path, text, *, agent=None):
    monkeypatch.setattr(server, "_set_session_context", lambda *a, **k: [])
    monkeypatch.setattr(server, "_wire_callbacks", lambda sid: None)
    for name in ("_apply_pending_model_switch", "_sync_agent_model_with_config",
                 "_sync_agent_compression_with_config", "_sync_agent_fallback_with_config",
                 "_sync_bot_capabilities", "_adopt_out_of_band_turns", "_sync_agent_daybreak",
                 "_stage_first_contact_onboarding_note", "_stage_onboarding_turn_note",
                 "_register_session_cwd"):
        monkeypatch.setattr(server, name, lambda *a, **k: None)
    monkeypatch.setattr(server, "_session_cwd", lambda session: str(tmp_path))
    seen = []

    def _route(agent, prompt, images):
        seen.append(prompt)
        raise _ReachedTurn(prompt)

    monkeypatch.setattr(server, "_route_turn_images", _route)
    session = {
        "agent": agent if agent is not None else _agent(), "session_key": "key", "profile_home": None,
        "history": [], "history_lock": threading.Lock(), "cols": 80,
    }
    st = server._TurnRun(agent=None, one_turn_restore=None, terminal_callback=None, receipt_committed=False)
    try:
        result = server._prepare_turn_input("sid", session, st, text, [])
    except _ReachedTurn as reached:
        return "reached", reached.prompt
    finally:
        server._release_turn_scopes("sid", session, st)
    if result is None:
        return "refused", None
    prompt = result[0] if isinstance(result, tuple) and result else (seen[0] if seen else None)
    return "passed", prompt


def test_tui_refuses_aggregate_refs_above_the_verified_window(tmp_path, monkeypatch):
    for name in ("a", "b", "c", "d"):
        (tmp_path / f"{name}.txt").write_text(name * 40_000, encoding="utf-8")
    text = "@file:a.txt @file:b.txt @file:c.txt @file:d.txt"
    status, _ = _run_prepare(monkeypatch, tmp_path, text)
    assert status == "refused"

    (tmp_path / "small.txt").write_text("SMALL-NOTE", encoding="utf-8")
    status, prompt = _run_prepare(monkeypatch, tmp_path, "@file:small.txt")
    assert status == "passed" and "SMALL-NOTE" in prompt


def test_tui_fallback_admission_uses_the_smaller_saved_primary_ceiling(tmp_path, monkeypatch):
    for name in ("a", "b", "c", "d"):
        (tmp_path / f"{name}.txt").write_text(name * 20_000, encoding="utf-8")
    text = "@file:a.txt @file:b.txt @file:c.txt @file:d.txt"
    primary = {
        "model": "primary-model", "provider": "custom", "base_url": "https://primary.example/v1",
        "compressor_model": "primary-model", "compressor_provider": "custom",
        "compressor_base_url": "https://primary.example/v1", "compressor_context_length": 32_768,
        "config_context_length": 131_072,
    }
    fallback_agent = _agent(
        _compressor(65_536, config_context_length=65_536), provider="openrouter",
        model="anthropic/claude-sonnet-4", base_url="https://openrouter.ai/api/v1",
        pin=131_072, fallback=True, primary=primary,
    )
    status, _ = _run_prepare(monkeypatch, tmp_path, text, agent=fallback_agent)
    assert status == "refused"

    fallback_agent._primary_runtime = None  # only the 65_536 fallback ceiling applies
    status, _ = _run_prepare(monkeypatch, tmp_path, text, agent=fallback_agent)
    assert status == "passed"


def test_tui_unknown_ceiling_refuses_parsed_refs_but_not_incidental_at(tmp_path, monkeypatch):
    (tmp_path / "small.txt").write_text("SMALL-NOTE", encoding="utf-8")
    agent = _agent(compressor=None)
    agent.context_compressor = None
    monkeypatch.setattr("hermes_cli.models_local.probe_lmstudio_loaded_context", lambda **kwargs: None)
    status, _ = _run_prepare(monkeypatch, tmp_path, "@file:small.txt", agent=agent)
    assert status == "refused"

    status, prompt = _run_prepare(monkeypatch, tmp_path, "write to person@example.com", agent=agent)
    assert status == "passed" and prompt == "write to person@example.com"
