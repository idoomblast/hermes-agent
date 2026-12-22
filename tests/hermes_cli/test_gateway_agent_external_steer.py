"""Supervisor steering for a CLI-served gateway session (HERMES_FLEET_STEER_FILE).

The CLI process owns the env var and the authenticated connection, so it drains
the private JSONL queue and forwards records through ``session.steer`` for its
own session. Only accepted records are removed; rejected/unconsumed records stay
in the file in order. Core agent code no longer reads this process-wide env.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from hermes_cli.gateway_agent import GatewayAgent, _read_external_steer
from hermes_cli.gateway_connection import GatewayConnection

SID = "local-ext-steer"


class FakeClient:
    def __init__(self, steer_status: str = "queued"):
        self.events = asyncio.Queue()
        self.calls: list[tuple[str, dict]] = []
        self.steer_status = steer_status

    async def rpc(self, method, *, _timeout=None, **params):
        self.calls.append((method, params))
        if method == "session.steer":
            if self.steer_status == "voice_stopped":
                return {"voice_stopped": True}
            return {"status": self.steer_status, "execution_generation": params.get("execution_generation")}
        return {"status": "ok"}


def _connect(client):
    @asynccontextmanager
    async def connect():
        yield client

    return connect


@pytest.fixture
def make_agent():
    connections = []

    def build(sid: str = SID, status: str = "queued"):
        client = FakeClient(status)
        conn = GatewayConnection(connect=_connect(client))
        conn.start(5)
        conn.state(sid)
        connections.append(conn)
        agent = GatewayAgent(connection=conn, session_id=sid)
        agent._generation = 7
        return agent, client

    yield build
    for conn in connections:
        conn.close()


def _queue(path, *texts):
    path.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts), encoding="utf-8")


@pytest.fixture
def steer_file(tmp_path, monkeypatch):
    path = tmp_path / "steer.jsonl"
    monkeypatch.setenv("HERMES_FLEET_STEER_FILE", str(path))
    return path


def _steer_calls(client):
    return [params for method, params in client.calls if method == "session.steer"]


def test_drain_forwards_queued_text_via_session_steer(make_agent, steer_file):
    _queue(steer_file, "focus on tests", "skip the legacy admin")
    agent, client = make_agent()

    agent._drain_external_steer()

    calls = _steer_calls(client)
    assert [c["text"] for c in calls] == ["focus on tests", "skip the legacy admin"]
    assert all(c["session_id"] == SID for c in calls)
    assert all(c["execution_generation"] == 7 for c in calls)
    assert steer_file.read_text(encoding="utf-8") == ""


def test_backlog_beyond_five_is_kept_and_delivered_by_a_second_drain(make_agent, steer_file):
    _queue(steer_file, *[f"m{i}" for i in range(6)])
    agent, client = make_agent()

    agent._drain_external_steer()
    assert [c["text"] for c in _steer_calls(client)] == [f"m{i}" for i in range(5)]
    assert [text for _, text in _read_external_steer(str(steer_file))] == ["m5"]

    agent._drain_external_steer()
    assert [c["text"] for c in _steer_calls(client)][-1] == "m5"
    assert steer_file.read_text(encoding="utf-8") == ""


def test_rejected_steer_keeps_the_record_and_does_not_overtake(make_agent, steer_file):
    _queue(steer_file, "first", "second")
    agent, client = make_agent(status="rejected")

    agent._drain_external_steer()
    assert len(_steer_calls(client)) == 1  # stop at the rejected head
    assert steer_file.read_text(encoding="utf-8").count("\n") == 2

    client.steer_status = "queued"
    agent._drain_external_steer()
    assert [c["text"] for c in _steer_calls(client)][-2:] == ["first", "second"]
    assert steer_file.read_text(encoding="utf-8") == ""


def test_missing_env_or_no_generation_is_a_noop(make_agent, steer_file, monkeypatch):
    _queue(steer_file, "held")
    agent, client = make_agent()
    agent._generation = None
    agent._drain_external_steer()
    assert _steer_calls(client) == []
    assert steer_file.read_text(encoding="utf-8") != ""

    agent._generation = 7
    monkeypatch.delenv("HERMES_FLEET_STEER_FILE", raising=False)
    agent._drain_external_steer()
    assert _steer_calls(client) == []


def test_garbage_and_partial_lines_stay_queued_while_valid_record_is_delivered(make_agent, steer_file):
    steer_file.write_bytes(
        b"not json\n"
        + (json.dumps({"text": "real"}) + "\n").encode("utf-8")
        + b'{"text": "unterminated"'
    )
    agent, client = make_agent()

    agent._drain_external_steer()

    assert [c["text"] for c in _steer_calls(client)] == ["real"]
    remaining = steer_file.read_bytes()
    assert remaining.startswith(b"not json\n")
    assert remaining.endswith(b'{"text": "unterminated"')


def test_two_private_queues_steer_their_own_sessions(make_agent, tmp_path, monkeypatch):
    """Each CLI process owns a private queue path; consuming one must not touch
    the other's file or address the other's session."""
    path_a = tmp_path / "a.jsonl"
    path_b = tmp_path / "b.jsonl"
    _queue(path_a, "for-a")
    _queue(path_b, "for-b")

    agent_a, client_a = make_agent(sid="local-a")
    agent_b, client_b = make_agent(sid="local-b")

    monkeypatch.setenv("HERMES_FLEET_STEER_FILE", str(path_a))
    agent_a._drain_external_steer()
    monkeypatch.setenv("HERMES_FLEET_STEER_FILE", str(path_b))
    agent_b._drain_external_steer()

    assert [c["text"] for c in _steer_calls(client_a)] == ["for-a"]
    assert [c["session_id"] for c in _steer_calls(client_a)] == ["local-a"]
    assert [c["text"] for c in _steer_calls(client_b)] == ["for-b"]
    assert [c["session_id"] for c in _steer_calls(client_b)] == ["local-b"]
    assert path_a.read_text(encoding="utf-8") == ""
    assert path_b.read_text(encoding="utf-8") == ""


def test_core_tool_boundary_no_longer_reads_the_process_env(steer_file):
    from agent.agent_runtime_helpers import apply_pending_steer_to_tool_results

    class _Agent:
        def _drain_pending_steer(self):
            return None

    _queue(steer_file, "must not be drained in the gateway process")
    messages = [{"role": "assistant", "content": ""}, {"role": "tool", "content": "ok"}]

    apply_pending_steer_to_tool_results(_Agent(), messages, num_tool_msgs=1)

    assert len(messages) == 2
    assert "must not be drained" in steer_file.read_text(encoding="utf-8")


def test_voice_stopped_counts_as_consumed(make_agent, steer_file):
    _queue(steer_file, "stop talking")
    agent, client = make_agent(status="voice_stopped")

    agent._drain_external_steer()

    assert len(_steer_calls(client)) == 1
    assert steer_file.read_text(encoding="utf-8") == ""
