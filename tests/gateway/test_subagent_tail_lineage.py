"""Read-only ``subagent.tail`` follows the conversation after a parent agent is evicted or rebuilt.

A background child outlives its parent turn; an idle-cache eviction or config-triggered rebuild
gives the session a new AIAgent object while the child keeps running. The roster and stored
transcript already find such a child by durable lineage; the live tail must too, or ``/agents``
shows the child with progress/output but no live transcript.
"""
import sys
import types
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest


class _Parent:
    pass


def _store(tmp_path, name):
    return SimpleNamespace(db_path=str(tmp_path / name / 'state.db'))


@pytest.mark.asyncio
@pytest.mark.parametrize('parent_mode', ['evicted', 'rebuilt'])
async def test_subagent_tail_follows_lineage_after_parent_eviction_or_rebuild(tmp_path, monkeypatch, parent_mode):
    from agent.subagents.registry import _register_subagent, _unregister_subagent
    from gateway import session_ancillary

    store = _store(tmp_path, 'home')
    foreign_store = _store(tmp_path, 'other-profile')
    transcript = tmp_path / 'child.log'
    transcript.write_text('hello tail', encoding='utf-8')

    old_parent = _Parent()
    old_parent.session_id, old_parent._session_db = 'conv-1', store
    rebuilt_parent = _Parent()
    rebuilt_parent.session_id, rebuilt_parent._session_db = 'conv-1', store

    child = SimpleNamespace(_delegate_parent_ref=weakref.ref(old_parent), _session_db=store,
                            _live_transcript_path=str(transcript))
    foreign_child = SimpleNamespace(_delegate_parent_ref=weakref.ref(old_parent), _session_db=foreign_store,
                                    _live_transcript_path=str(transcript))
    other_conv = SimpleNamespace(_delegate_parent_ref=weakref.ref(old_parent), _session_db=store,
                                 _live_transcript_path=str(transcript))
    for subagent_id, agent, owner in (
        ('tail-lineage', child, 'conv-1'),
        ('tail-foreign', foreign_child, 'conv-1'),
        ('tail-other-conv', other_conv, 'conv-2'),
    ):
        _register_subagent({'subagent_id': subagent_id, 'agent': agent, 'owner_agent_session_id': owner})

    try:
        live = SimpleNamespace(route='route-1', source=None, event_stream=SimpleNamespace(lock=nullcontext()))
        parent = None if parent_mode == 'evicted' else rebuilt_parent
        authority = SimpleNamespace(persistence=store, sessions={'conv-1': live}, runner=SimpleNamespace(),
                                    agent=lambda ref: parent)
        connection = SimpleNamespace(authority=authority)
        ref = SimpleNamespace(session_id='conv-1', profile_id='fixture')
        managed = types.ModuleType('gateway.session_managed_worker')
        managed.managed_policy = lambda authority, ref: None
        monkeypatch.setitem(sys.modules, 'gateway.session_managed_worker', managed)
        monkeypatch.setattr(session_ancillary, 'authorize', lambda *a, **k: None)
        monkeypatch.setattr(session_ancillary, '_require_current_route', lambda *a, **k: None)

        async def tail(subagent_id):
            return await session_ancillary.read(
                connection, ref, {'session_id': 'conv-1', 'subagent_id': subagent_id}, kind='tail')

        assert await tail('tail-lineage') == {
            'subagent_id': 'tail-lineage', 'available': True, 'text': 'hello tail', 'truncated': False,
        }
        for denied in ('tail-foreign', 'tail-other-conv'):
            assert (await tail(denied))['available'] is False, denied
    finally:
        for subagent_id in ('tail-lineage', 'tail-foreign', 'tail-other-conv'):
            _unregister_subagent(subagent_id)
