"""Desktop/TUI sessions must adopt live compression config on the next turn.

Regression for #95151: ``_sync_agent_model_with_config`` only compared the
model/provider. After ``hermes config set compression.threshold_tokens 100000``
the already-open session kept the computed threshold from agent creation.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.context_compressor import ContextCompressor
from tui_gateway import server


def _session_with_compressor(**compression_ctor):
    compressor = ContextCompressor(
        model="gpt-5.6-sol",
        threshold_percent=0.85,
        config_context_length=272_000,
        quiet_mode=True,
        **compression_ctor,
    )
    agent = SimpleNamespace(
        model="gpt-5.6-sol",
        provider="openai-codex",
        context_compressor=compressor,
        compression_enabled=True,
        compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction=False,
        codex_responses_compact_threshold=200_000,
    )
    return {
        "agent": agent,
        "session_key": "session-95151",
    }, compressor


def test_live_threshold_tokens_applies_on_next_turn_without_rebuild(monkeypatch):
    session, compressor = _session_with_compressor()
    stale = compressor.threshold_tokens
    assert stale > 100_000

    monkeypatch.setattr(
        server,
        "_load_cfg",
        lambda: {
            "model": {
                "default": "gpt-5.6-sol",
                "provider": "openai-codex",
                "context_length": 272_000,
            },
            "compression": {
                "threshold_tokens": 100_000,
                "proactive_prune_tokens": 48_000,
                "idle_compact_after_seconds": 1800,
                "tail_mode": "lean",
            },
        },
    )

    live_agent = session["agent"]
    server._sync_agent_compression_with_config("sid-95151", session)

    assert session["agent"] is live_agent
    assert compressor.threshold_tokens == 100_000
    assert compressor.proactive_prune_tokens == 48_000
    assert compressor.tail_mode == "lean"
    assert live_agent.compression_idle_compact_after_seconds == 1800


def test_live_codex_native_compaction_applies_on_next_turn(monkeypatch):
    session, _ = _session_with_compressor()

    monkeypatch.setattr(
        server,
        "_load_cfg",
        lambda: {"compression": {"codex_responses_native": True}},
    )

    server._sync_agent_compression_with_config("sid-95151", session)

    assert session["agent"].codex_responses_native_compaction is True


def test_live_codex_native_threshold_applies_on_next_turn(monkeypatch):
    session, _ = _session_with_compressor()

    monkeypatch.setattr(
        server,
        "_load_cfg",
        lambda: {
            "compression": {"codex_responses_compact_threshold": 120_000}
        },
    )

    server._sync_agent_compression_with_config("sid-95151", session)

    assert session["agent"].codex_responses_compact_threshold == 120_000


def test_unchanged_compression_config_is_noop(monkeypatch):
    session, compressor = _session_with_compressor(threshold_tokens_cap=100_000)
    cfg = {
        "model": {"context_length": 272_000},
        "compression": {"threshold_tokens": 100_000},
    }
    monkeypatch.setattr(server, "_load_cfg", lambda: cfg)
    session["config_compression_seen"] = server._tui_compression_config_signature(cfg)

    compressor.threshold_tokens = 99_999
    server._sync_agent_compression_with_config("sid-95151", session)

    assert compressor.threshold_tokens == 99_999


def _default_cap():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    return DEFAULT_CONFIG["compression"]["threshold_tokens"]


def _with_default_cap(trigger: int) -> int:
    cap = _default_cap()
    return min(trigger, cap) if cap else trigger


def test_clearing_threshold_tokens_restores_default_cap(monkeypatch):
    session, compressor = _session_with_compressor(threshold_tokens_cap=100_000)
    assert compressor.threshold_tokens == 100_000

    monkeypatch.setattr(
        server,
        "_load_cfg",
        lambda: {
            "model": {"context_length": 272_000},
            "compression": {},
        },
    )
    server._sync_agent_compression_with_config("sid-95151", session)

    # Key removal restores what a fresh agent build installs (merged DEFAULT_CONFIG).
    assert compressor.threshold_tokens_cap == _default_cap()
    assert compressor.threshold_tokens > 100_000


def test_absent_threshold_tokens_keeps_default_cap_on_1m_window(monkeypatch):
    """#117093: the live read is unmerged (missing key = unset), while agent construction reads the
    merged config. A config.yaml without compression.threshold_tokens must leave the live session on
    the same cap a fresh build installs, not re-derive a different trigger at the first turn's sync."""
    compressor = ContextCompressor(
        model="unset-test-model",
        threshold_percent=0.85,
        config_context_length=1_000_000,
        threshold_tokens_cap=_default_cap(),
        quiet_mode=True,
    )
    agent = SimpleNamespace(
        model="unset-test-model",
        provider="",
        context_compressor=compressor,
        compression_enabled=True,
        compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction=False,
        codex_responses_compact_threshold=200_000,
    )
    session = {"agent": agent, "session_key": "session-unset"}
    assert compressor.threshold_tokens == _with_default_cap(850_000)

    # The pin is scoped to the configured default route (#116467); that scoping has its own tests,
    # this one is about the cap, so keep the 1M window in scope for the bare test runtime.
    from agent import agent_init

    monkeypatch.setattr(agent_init, "config_context_length_for_runtime", lambda _agent, _cfg=None: 1_000_000)
    _sync_with_cfg(monkeypatch, session, {"model": {"context_length": 1_000_000}, "compression": {}})

    assert compressor.threshold_tokens_cap == _default_cap()
    # threshold is absent too, so the derived 0.50 ratio applies under the default cap.
    assert compressor.threshold_tokens == _with_default_cap(500_000)





# ── Unset semantics (#94724 review finding on #95980) ────────────────────
# ``_apply_live_compression_config`` used to act only on PRESENT keys, so
# removing tail_mode / context_length / target_ratio / model_thresholds /
# proactive_prune_* / protect_last_n / min_tail_user_messages / threshold /
# idle_compact_after_seconds from config.yaml left stale values active in
# live sessions forever. Absence must restore the normalized default (or the
# model-derived value) through the same derivation the agent-construction
# path uses.


def _neutral_session(**compression_ctor):
    """Session on a model with no per-model threshold override in play."""
    compressor = ContextCompressor(
        model="unset-test-model",
        config_context_length=600_000,  # >=512K: no small-context floor
        quiet_mode=True,
        **compression_ctor,
    )
    agent = SimpleNamespace(
        model="unset-test-model",
        provider="",
        base_url="",
        context_compressor=compressor,
        compression_enabled=True,
        compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction=False,
        codex_responses_compact_threshold=200_000,
    )
    return {"agent": agent, "session_key": "session-unset"}, compressor


def _sync_with_cfg(monkeypatch, session, cfg):
    monkeypatch.setattr(server, "_load_cfg", lambda: cfg)
    server._sync_agent_compression_with_config("sid-unset", session)


def test_removing_compressor_keys_restores_fresh_build_values(monkeypatch):
    """Absent keys must land on exactly what a fresh ContextCompressor installs, not stale values."""
    session, compressor = _neutral_session(
        tail_mode="legacy",
        summary_target_ratio=0.60,
        protect_last_n=5,
        proactive_prune_tokens=48_000,
        proactive_prune_min_result_chars=30_000,
        proactive_prune_min_reclaim_tokens=1,
        min_tail_user_messages=4,
        model_thresholds={"unset-test-model": 0.95},
    )
    assert compressor.threshold_percent == 0.95
    _sync_with_cfg(monkeypatch, session, {"compression": {}})

    _, fresh = _neutral_session()
    for attr in (
        "tail_mode",
        "summary_target_ratio",
        "protect_last_n",
        "proactive_prune_tokens",
        "proactive_prune_min_result_chars",
        "proactive_prune_min_reclaim_tokens",
        "min_tail_user_messages",
        "model_thresholds",
        "threshold_percent",  # the stale per-model override must stop steering the live threshold
    ):
        assert getattr(compressor, attr) == getattr(fresh, attr), attr


def test_boolean_prune_trigger_matches_fresh_build(monkeypatch):
    """Hot reload parses YAML booleans like agent_init: a bool is never a count (`true` is not a 1-token
    trigger); it keeps the default."""
    session, compressor = _session_with_compressor()
    for raw, expected in ((True, 0), (False, 0)):
        monkeypatch.setattr(server, "_load_cfg", lambda raw=raw: {"compression": {"proactive_prune_tokens": raw}})
        server._sync_agent_compression_with_config("sid-bool", session)
        assert compressor.proactive_prune_tokens == expected
    monkeypatch.setattr(server, "_load_cfg", lambda: {"compression": {"proactive_prune_min_reclaim_tokens": True}})
    server._sync_agent_compression_with_config("sid-bool", session)
    assert compressor.proactive_prune_min_reclaim_tokens == 4_096
    # Non-prune keys keep their existing reload coercion (protect_last_n: false -> 0, as agent_init's int()).
    monkeypatch.setattr(server, "_load_cfg", lambda: {"compression": {"protect_last_n": False}})
    server._sync_agent_compression_with_config("sid-bool", session)
    assert compressor.protect_last_n == 0


@pytest.mark.parametrize("raw", [50, 0])
def test_live_prune_result_floor_matches_fresh_build(monkeypatch, raw):
    session, compressor = _neutral_session(proactive_prune_min_result_chars=30_000)
    _, fresh = _neutral_session(proactive_prune_min_result_chars=raw)
    _sync_with_cfg(monkeypatch, session, {"compression": {"proactive_prune_min_result_chars": raw}})
    assert compressor.proactive_prune_min_result_chars == fresh.proactive_prune_min_result_chars


@pytest.mark.parametrize("write_fails", [True, False])
def test_post_archive_noop_names_the_actual_reason(tmp_path, monkeypatch, write_fails):
    from agent.context_compressor import _estimate_msg_budget_tokens
    from tests.agent.test_proactive_prune_archive import _compressor, _round

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read"}]
    for i in range(8):
        messages += _round(i, "original output\n" + "x" * 12_000 if i == 0 else "ok")
    messages.append({"role": "user", "content": "continue"})
    compressor = _compressor()
    candidate, count = compressor._prune_old_tool_results(
        messages, protect_tail_count=compressor.protect_last_n,
        protect_tail_tokens=None, min_prune_chars=compressor.proactive_prune_min_result_chars)
    assert count == 1
    before = sum(map(_estimate_msg_budget_tokens, messages))
    # The bare stub exactly meets the gate; a successful archive's pointer pushes it below.
    compressor.proactive_prune_min_reclaim_tokens = before - sum(map(_estimate_msg_budget_tokens, candidate))
    if write_fails:
        monkeypatch.setattr("tools.results.write_pruned_original", lambda *args: None)
    with patch.object(compressor, "_warn_reclamation_no_op") as warn:
        result, count = compressor.prune_tool_results_only(messages, current_tokens=600_000)
    assert result is messages and count == 0
    reason = "prune:archive_write_failed" if write_fails else "prune:reclaim_below_minimum"
    warn.assert_called_once_with(reason, 600_000, before=before)


def test_removing_threshold_restores_derived_default(monkeypatch):
    session, compressor = _neutral_session(threshold_percent=0.85)
    assert compressor.threshold_percent == 0.85
    _sync_with_cfg(
        monkeypatch,
        session,
        {"model": {"context_length": 600_000}, "compression": {}},
    )
    assert compressor._config_threshold_percent == 0.50
    assert compressor.threshold_percent == 0.50
    # The absent cap key restores DEFAULT_CONFIG's cap on top of the derived ratio trigger.
    assert compressor.threshold_tokens == _with_default_cap(int(600_000 * 0.50))


def test_removing_context_length_reinfers_from_model_metadata(monkeypatch):
    import agent.context_compressor as cc_mod

    session, compressor = _neutral_session()
    assert compressor.context_length == 600_000

    monkeypatch.setattr(
        cc_mod,
        "get_model_context_length",
        lambda *a, **k: 1_000_000,
    )
    _sync_with_cfg(monkeypatch, session, {"model": {}, "compression": {}})
    assert compressor._config_context_length is None
    assert compressor.context_length == 1_000_000
    assert compressor.threshold_tokens == _with_default_cap(int(1_000_000 * 0.50))


def test_live_checkpoint_required_reaches_the_prune_gate(monkeypatch):
    """The proactive prune bypasses the checkpoint hook, so its call-site gate must see a live flip."""
    session, _ = _neutral_session()
    session["agent"].compression_checkpoint_required = False
    _sync_with_cfg(monkeypatch, session, {"compression": {"checkpoint_required": True}})
    assert session["agent"].compression_checkpoint_required is True
    _sync_with_cfg(monkeypatch, session, {"compression": {}})
    assert session["agent"].compression_checkpoint_required is False


def test_removing_idle_compact_after_seconds_restores_zero(monkeypatch):
    session, _ = _neutral_session()
    session["agent"].compression_idle_compact_after_seconds = 1800
    _sync_with_cfg(monkeypatch, session, {"compression": {}})
    assert session["agent"].compression_idle_compact_after_seconds == 0


def test_removing_enabled_restores_true(monkeypatch):
    session, _ = _neutral_session()
    session["agent"].compression_enabled = False
    _sync_with_cfg(monkeypatch, session, {"compression": {}})
    assert session["agent"].compression_enabled is True


def test_removing_codex_native_compaction_restores_route_default(monkeypatch):
    from agent.native_compaction import native_compaction_context_management

    session, _ = _neutral_session()
    agent = session["agent"]
    agent.provider = "openai-codex"
    agent.api_mode = "codex_responses"
    agent.base_url = "https://chatgpt.com/backend-api/codex"
    _sync_with_cfg(monkeypatch, session, {"compression": {"codex_responses_native": False}})
    assert native_compaction_context_management(agent, is_codex_backend=True) is None
    _sync_with_cfg(monkeypatch, session, {"compression": {}})
    assert native_compaction_context_management(agent, is_codex_backend=True)
    agent.provider, agent.model, agent.base_url = "openai", "gpt-5.6", "https://api.openai.com/v1"
    assert native_compaction_context_management(agent, is_codex_backend=False) is None


@pytest.mark.parametrize("compression", [{}, {"codex_responses_compact_threshold": None}])
def test_removing_codex_native_threshold_follows_local_trigger(monkeypatch, caplog, compression):
    from agent.native_compaction import native_compaction_context_management

    session, _ = _neutral_session()
    agent = session["agent"]
    agent.provider = "openai-codex"
    agent.api_mode = "codex_responses"
    agent.base_url = "https://chatgpt.com/backend-api/codex"
    agent.codex_responses_compact_threshold = 120_000
    _sync_with_cfg(monkeypatch, session, {"compression": {"codex_responses_native": True, **compression}})
    assert agent.codex_responses_compact_threshold is None
    assert "codex_responses_compact_threshold" not in caplog.text
    payload = native_compaction_context_management(agent, is_codex_backend=True)
    assert payload == [{"type": "compaction", "compact_threshold": agent.context_compressor.threshold_tokens - 8192}]


def test_apply_live_compression_config_is_self_contained():
    # Regression for #115572: _apply_live_compression_config referenced
    # is_truthy_value without importing it, so a direct (non-rebound) call
    # raised NameError. The module must not depend on server.py injecting the
    # name via method_ctx.bind_module.
    from tui_gateway.session_compression import _apply_live_compression_config

    agent = SimpleNamespace(
        model="unset-test-model",
        provider="",
        context_compressor=None,
        compression_enabled=True,
        compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction=False,
        codex_responses_compact_threshold=200_000,
    )
    _apply_live_compression_config(agent, {"compression": {"enabled": True}})
    assert agent.compression_enabled is True
    from agent.native_compaction import native_compaction_context_management
    assert native_compaction_context_management(agent, is_codex_backend=False) is None


def test_signature_tracks_custom_provider_context_pins():
    """A per-model custom_providers pin must re-apply on the next TUI turn.

    The signature drives ``_sync_agent_model_with_config``: without the pin in
    it, editing ``custom_providers[].models.<m>.context_length`` stayed
    invisible to an open session until the process restarted.
    """
    from tui_gateway.session_compression import _tui_compression_config_signature

    def cfg(context_length):
        return {
            "model": {"default": "glm-5.3", "provider": "custom:omniidoomai"},
            "compression": {},
            "custom_providers": [
                {
                    "name": "OmniIdoomAI",
                    "base_url": "https://omni.idoom.me/v1",
                    "models": {"glm-5.3": {"context_length": context_length}},
                }
            ],
        }

    sig_a = _tui_compression_config_signature(cfg(512_000))
    sig_b = _tui_compression_config_signature(cfg(262_144))

    assert dict(sig_a)["custom_providers.context_lengths"] == (
        ("https://omni.idoom.me/v1", "", (("glm-5.3", "512000"),)),
    )
    assert sig_a != sig_b


def _custom_provider_cfg(context_length):
    return {
        "custom_providers": [
            {
                "name": "OmniIdoomAI",
                "base_url": "https://omni.idoom.me/v1",
                "models": {"glm-5.3": {"context_length": context_length}},
            }
        ],
        "compression": {},
    }


def _custom_provider_session():
    from types import SimpleNamespace

    compressor = ContextCompressor(
        model="glm-5.3",
        config_context_length=512_000,
        quiet_mode=True,
    )
    compressor._config_context_length = 512_000
    agent = SimpleNamespace(
        model="glm-5.3",
        provider="custom:omniidoomai",
        base_url="https://omni.idoom.me/v1",
        context_compressor=compressor,
        compression_enabled=True,
        compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction=False,
        codex_responses_compact_threshold=200_000,
        _config_context_length=512_000,
    )
    return {"agent": agent, "session_key": "session-cp"}, compressor


def test_live_sync_applies_changed_custom_provider_context_pin(monkeypatch):
    session, compressor = _custom_provider_session()
    assert compressor.context_length == 512_000

    _sync_with_cfg(monkeypatch, session, _custom_provider_cfg(262_144))

    assert compressor._config_context_length == 262_144
    assert compressor.context_length == 262_144
    assert session["agent"]._config_context_length == 262_144
    assert compressor.custom_providers[0]["models"]["glm-5.3"]["context_length"] == 262_144


def test_removed_custom_provider_pin_reinfers_context(monkeypatch):
    import agent.context_compressor as cc_mod

    session, compressor = _custom_provider_session()
    monkeypatch.setattr(cc_mod, "get_model_context_length", lambda *a, **k: 1_000_000)

    _sync_with_cfg(monkeypatch, session, {"custom_providers": [], "compression": {}})

    assert compressor._config_context_length is None
    assert session["agent"]._config_context_length is None
    assert compressor.context_length == 1_000_000


def _providers_cfg(pin):
    entry = {
        "api": "https://gateway.example.com/v1",
        "models": {"fable": {"context_length": pin}} if pin is not None else {},
    }
    return {"providers": {"model-proxy": entry}, "compression": {}}


def test_live_sync_applies_changed_providers_mapping_pin(monkeypatch):
    """The v12+ ``providers:`` mapping is resolved at construction; editing its
    per-model pin must reach the live compressor on the next turn."""
    from types import SimpleNamespace

    compressor = ContextCompressor(model="fable", config_context_length=512_000, quiet_mode=True)
    compressor._config_context_length = 512_000
    agent = SimpleNamespace(
        model="fable",
        provider="custom:model-proxy",
        base_url="https://gateway.example.com/v1",
        context_compressor=compressor,
        compression_enabled=True,
        compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction=False,
        codex_responses_compact_threshold=200_000,
        _config_context_length=512_000,
    )
    session = {"agent": agent, "session_key": "session-providers-pin"}
    assert compressor.context_length == 512_000

    _sync_with_cfg(monkeypatch, session, _providers_cfg(262_144))
    assert compressor._config_context_length == 262_144
    assert compressor.context_length == 262_144
    assert agent._config_context_length == 262_144

    # Second sync with an already populated seen-signature must still re-apply
    # when the pin changes again (no stale cache from the first sync).
    _sync_with_cfg(monkeypatch, session, _providers_cfg(131_072))
    assert compressor._config_context_length == 131_072
    assert compressor.context_length == 131_072


def test_live_sync_applies_entry_level_provider_pin(monkeypatch):
    """A provider-level ``context_length`` (no per-model pin) is a documented
    fallback: editing it must update the live compressor as well."""
    from types import SimpleNamespace

    compressor = ContextCompressor(model="any-model", config_context_length=100_000, quiet_mode=True)
    compressor._config_context_length = 100_000
    agent = SimpleNamespace(
        model="any-model",
        provider="custom:legacy",
        base_url="https://legacy.example.com/v1",
        context_compressor=compressor,
        compression_enabled=True,
        compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction=False,
        codex_responses_compact_threshold=200_000,
        _config_context_length=100_000,
    )
    session = {"agent": agent, "session_key": "session-entry-pin"}
    cfg = {
        "custom_providers": [
            {"name": "Legacy", "base_url": "https://legacy.example.com/v1", "context_length": 50_000}
        ],
        "compression": {},
    }

    _sync_with_cfg(monkeypatch, session, cfg)
    assert compressor._config_context_length == 50_000
    assert compressor.context_length == 50_000


def _write_config(home, payload):
    import os
    from ruamel.yaml import YAML as _YAML

    os.makedirs(home, exist_ok=True)
    with open(os.path.join(home, "config.yaml"), "w", encoding="utf-8") as handle:
        _YAML().dump(payload, handle)


def _moa_payload(pin, *, model_pin=None):
    payload = {
        "moa": {
            "default_preset": "p",
            "presets": {
                "p": {
                    "enabled": True,
                    "reference_models": [{"provider": "openrouter", "model": "openai/gpt-5.5"}],
                    "aggregator": {"provider": "custom:example", "model": "example-model"},
                }
            },
        },
        "providers": {
            "example": {
                "api": "http://127.0.0.1:1/v1",
                "default_model": "example-model",
                "models": {"example-model": {"context_length": pin}} if pin is not None else {},
            }
        },
        "model": {"default": "p", "provider": "moa"},
        "compression": {},
    }
    if model_pin is not None:
        payload["model"]["context_length"] = model_pin
    return payload


def _moa_session(payload):
    from hermes_cli.config import get_compatible_custom_providers

    compressor = ContextCompressor(
        model="p",
        base_url="http://127.0.0.1/v1",
        provider="moa",
        custom_providers=get_compatible_custom_providers(payload),
        quiet_mode=True,
    )
    agent = SimpleNamespace(
        model="p",
        provider="moa",
        base_url="http://127.0.0.1/v1",
        context_compressor=compressor,
        compression_enabled=True,
        compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction=False,
        codex_responses_compact_threshold=200_000,
    )
    return {"agent": agent, "session_key": "session-moa"}, compressor


def test_unpinned_moa_window_follows_a_changed_aggregator_pin(monkeypatch, tmp_path):
    """No explicit pin was ever stored, yet the window comes from the aggregator's provider pin:
    editing or removing it must re-resolve the live compressor instead of keeping the old window."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.model_metadata._resolve_endpoint_context_length", lambda *a, **k: None)

    initial = _moa_payload(600_000)
    _write_config(tmp_path, initial)
    session, compressor = _moa_session(initial)
    agent = session["agent"]
    assert compressor.context_length == 600_000
    _sync_with_cfg(monkeypatch, session, initial)
    assert compressor.context_length == 600_000

    edited = _moa_payload(262_144)
    _write_config(tmp_path, edited)
    _sync_with_cfg(monkeypatch, session, edited)

    assert agent._config_context_length is None
    assert compressor.context_length == 262_144
    fresh_payload = _moa_payload(262_144)
    _, fresh = _moa_session(fresh_payload)
    assert compressor.threshold_tokens == fresh.threshold_tokens
    assert compressor.threshold_percent == fresh.threshold_percent
    assert compressor._config_context_length is None

    # Removing the pin altogether falls back to metadata resolution.
    monkeypatch.setattr("agent.context_compressor.get_model_context_length", lambda *a, **k: 999_000)
    removed = _moa_payload(None)
    _write_config(tmp_path, removed)
    _sync_with_cfg(monkeypatch, session, removed)
    assert compressor.context_length == 999_000


def test_compression_only_edit_does_not_re_resolve_the_window(monkeypatch, tmp_path):
    """A compression-only edit must keep the resolved window untouched (no metadata re-probe)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.model_metadata._resolve_endpoint_context_length", lambda *a, **k: None)
    initial = _moa_payload(600_000)
    _write_config(tmp_path, initial)
    session, compressor = _moa_session(initial)
    _sync_with_cfg(monkeypatch, session, initial)
    compressor._resolved_context_length = 777_777

    edited = _moa_payload(600_000)
    edited["compression"] = {"threshold": 0.42}
    _write_config(tmp_path, edited)
    _sync_with_cfg(monkeypatch, session, edited)

    assert compressor._resolved_context_length == 777_777


def _lmstudio_session(*, pin=None, effective=None):
    from hermes_cli.models_local import LMStudioLoadResult

    compressor = ContextCompressor(
        model="qwen-local",
        base_url="http://127.0.0.1:1234/v1",
        provider="lmstudio",
        config_context_length=effective,
        quiet_mode=True,
    )
    compressor._config_context_length = effective
    if effective is not None:
        compressor.context_length = effective
    agent = SimpleNamespace(
        model="qwen-local",
        provider="lmstudio",
        base_url="http://127.0.0.1:1234/v1",
        api_key="",
        context_compressor=compressor,
        compression_enabled=True,
        compression_idle_compact_after_seconds=0,
        codex_responses_native_compaction=False,
        codex_responses_compact_threshold=200_000,
        _config_context_length=pin,
    )
    return {"agent": agent, "session_key": "session-lmstudio"}, compressor, LMStudioLoadResult


def _lmstudio_cfg(pin):
    return {
        "model": {"default": "qwen-local", "provider": "lmstudio", "base_url": "http://127.0.0.1:1234/v1",
                  **({"context_length": pin} if pin is not None else {})},
        "compression": {},
    }


@pytest.mark.parametrize(
    ("pin", "verified", "expected"),
    [(131_072, 65_536, 65_536), (32_768, 65_536, 32_768), (49_152, 65_536, 49_152)],
)
def test_lmstudio_live_pin_is_clamped_by_the_verified_loaded_window(monkeypatch, tmp_path, pin, verified, expected):
    """Construction clamps the window to min(verified runtime, explicit pin); live sync must too,
    without ever issuing a model load."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    session, compressor, _ = _lmstudio_session(effective=65_536)
    agent = session["agent"]
    monkeypatch.setattr(
        "hermes_cli.models_local.probe_lmstudio_loaded_context",
        lambda **kwargs: verified,
    )
    calls = []
    monkeypatch.setattr(
        "hermes_cli.models_local.ensure_lmstudio_model_loaded",
        lambda *a, **k: calls.append(a) or verified,
    )

    _sync_with_cfg(monkeypatch, session, _lmstudio_cfg(pin))

    assert compressor.context_length == expected
    assert compressor._config_context_length == expected
    assert agent._config_context_length == pin
    assert calls == []
    # A deferred re-resolution must still honor the clamped effective ceiling.
    compressor._resolved_context_length = None
    assert compressor.context_length == expected


def test_lmstudio_pin_removal_keeps_the_verified_window(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    session, compressor, _ = _lmstudio_session(pin=131_072, effective=65_536)
    monkeypatch.setattr("hermes_cli.models_local.probe_lmstudio_loaded_context", lambda **kwargs: 65_536)

    _sync_with_cfg(monkeypatch, session, _lmstudio_cfg(None))

    assert session["agent"]._config_context_length is None
    assert compressor.context_length == 65_536


def test_lmstudio_unverifiable_probe_permits_a_decrease_but_not_an_increase(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    session, compressor, _ = _lmstudio_session(pin=131_072, effective=65_536)
    monkeypatch.setattr("hermes_cli.models_local.probe_lmstudio_loaded_context", lambda **kwargs: None)

    _sync_with_cfg(monkeypatch, session, _lmstudio_cfg(32_768))
    assert compressor.context_length == 32_768

    _sync_with_cfg(monkeypatch, session, _lmstudio_cfg(131_072))
    assert compressor.context_length == 32_768
