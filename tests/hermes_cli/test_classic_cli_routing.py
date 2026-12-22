"""The classic CLI is main's HermesCLI again: `hermes` / `hermes chat` (interactive and -q) reach
``cli.main``; only stream-json and the safe-mode bypass keep the gateway transport client."""
import argparse
import sys
import types

import pytest


def _args(**kw):
    base = dict(command="chat", query=None, model=None, provider=None, toolsets=None, skills=None,
                verbose=None, quiet=False, image=None, resume=None, worktree=False, checkpoints=False,
                pass_session_id=False, max_turns=None, output_format="text", tui=False, cli=True,
                safe_mode=False, ignore_user_config=False, continue_last=None, yolo=False,
                ignore_rules=False, source=None, query_file=None, oneshot_exit=False, compact=False,
                run_budget=None, reasoning=None, accept_hooks=False)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def routed(monkeypatch):
    import hermes_cli.main as m
    calls = {}
    fake_cli = types.ModuleType("cli")
    fake_cli.main = lambda **kw: calls.setdefault("cli_main", kw)
    monkeypatch.setitem(sys.modules, "cli", fake_cli)
    import hermes_cli.gateway_chat_startup as startup
    monkeypatch.setattr(startup, "launch_gateway_chat", lambda args: calls.setdefault("gateway", args) and 0)
    for name in ("_resolve_chat_session_args", "_warn_retired_xai_models", "_start_chat_background_prefetch",
                 "_pin_kanban_board_env", "_confirm_startup_expensive_model_override",
                 "_guard_noninteractive_user_config"):
        monkeypatch.setattr(m, name, lambda *a, **k: None)
    monkeypatch.setattr(m, "_resolve_use_tui", lambda args: False)
    monkeypatch.setattr(m, "_has_any_provider_configured", lambda: True)
    import hermes_cli.free_tier_bootstrap as boot
    monkeypatch.setattr(boot, "run_bootstrap", lambda **k: None)
    import hermes_cli.observability.shared_metrics_consent as consent
    monkeypatch.setattr(consent, "offer_consent_before_chat", lambda args: None)
    import hermes_cli.observability.shared_metrics_process as proc
    monkeypatch.setattr(proc, "begin_process", lambda name: None)
    return m, calls


def test_interactive_chat_runs_main_hermes_cli(routed):
    m, calls = routed
    m.cmd_chat(_args())
    assert "cli_main" in calls and "gateway" not in calls


def test_query_runs_main_hermes_cli(routed):
    m, calls = routed
    m.cmd_chat(_args(query="hello"))
    assert calls["cli_main"]["query"] == "hello" and "gateway" not in calls


class TestExplicitQueryBeatsAmbientTui:
    """An explicit query yields an ambient TUI to classic one-shot chat."""

    def test_query_with_reasoning_runs_classic_oneshot_not_tui(self, routed, monkeypatch):
        m, calls = routed
        monkeypatch.setattr(m, "_resolve_use_tui", lambda args: True)

        def _not_reached(args):
            raise AssertionError("TUI flag validation ran after query yield")

        monkeypatch.setattr(m, "_refuse_unforwarded_tui_flags", _not_reached)
        args = _args(query="hello", reasoning="high")
        m.cmd_chat(args)
        assert calls["cli_main"]["query"] == "hello"
        assert calls["cli_main"]["oneshot"] is True
        assert calls["cli_main"]["reasoning"] == "high"
        assert "gateway" not in calls

    def test_query_file_is_read_before_surface_decision(self, routed, monkeypatch, tmp_path):
        m, calls = routed
        qf = tmp_path / "q.txt"
        qf.write_text("from the file", encoding="utf-8")
        monkeypatch.setattr(m, "_resolve_use_tui", lambda args: True)
        args = _args(query=None, query_file=str(qf))
        m.cmd_chat(args)
        assert calls["cli_main"]["query"] == "from the file"
        assert calls["cli_main"]["oneshot"] is True

    def test_explicit_tui_flag_still_keeps_tui_and_refuses_reasoning(self, routed, monkeypatch):
        m, calls = routed
        monkeypatch.setattr(m, "_resolve_use_tui", lambda args: True)
        args = _args(query="hello", reasoning="high", tui=True)
        with pytest.raises(SystemExit) as exc:
            m.cmd_chat(args)
        assert exc.value.code == 2
        assert "cli_main" not in calls

    def test_explicit_tui_flag_keeps_tui_for_query(self, routed, monkeypatch):
        m, calls = routed
        monkeypatch.setattr(m, "_resolve_use_tui", lambda args: True)
        launched = {}

        def _fake_launch(*a, **k):
            launched["args"] = (a, k)
            raise SystemExit(0)

        monkeypatch.setattr(m, "_launch_tui", _fake_launch)
        monkeypatch.setattr(m, "_refuse_unforwarded_tui_flags", lambda args: None)
        args = _args(query="hello", tui=True)
        with pytest.raises(SystemExit):
            m.cmd_chat(args)
        assert "args" in launched
        assert "cli_main" not in calls

    def test_non_tui_query_keeps_existing_oneshot_contract(self, routed, monkeypatch):
        m, calls = routed
        monkeypatch.setattr(m, "_resolve_use_tui", lambda args: False)
        args = _args(query="hello")
        m.cmd_chat(args)
        assert calls["cli_main"]["query"] == "hello"
        assert calls["cli_main"]["oneshot"] is False


class TestQueryFileGuardParity:
    """A file-backed query must hit the same fail-closed noninteractive config
    guard a literal ``-q`` does (the guard runs before the file is read)."""

    def test_query_file_is_treated_as_noninteractive_by_the_guard(self, tmp_path, monkeypatch):
        import logging

        import hermes_cli.main as main_mod

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
        (tmp_path / "config.yaml").write_text("model: [unterminated\n", encoding="utf-8")
        args = _args(query=None, query_file=str(tmp_path / "q.txt"))
        assert args.query is None  # file has not been read yet at guard time

        with pytest.raises(SystemExit) as exc:
            main_mod._guard_noninteractive_user_config(args)

        assert exc.value.code == 2
        assert getattr(args, "_noninteractive_config_validated", False) is False

    def test_query_file_guard_does_not_validate_when_query_is_absent(self, monkeypatch):
        import hermes_cli.main as main_mod

        monkeypatch.delenv("HERMES_HOME", raising=False)
        args = _args(query=None, query_file=None)
        main_mod._guard_noninteractive_user_config(args)
        assert not getattr(args, "_noninteractive_config_validated", False)
