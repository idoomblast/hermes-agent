"""Live compression: config hot-reload onto a running agent, pending model switch apply, /compress
(CompressionLockHeld when a turn holds the lock), session-key sync after compress. Bodies are rebound
onto server.py's globals (method_ctx.bind_module) and reference them bare."""

from __future__ import annotations

import contextlib
from typing import Any

from .method_ctx import bind_module


def _tui_compression_config_signature(cfg: dict | None) -> tuple:
    """Stable snapshot of compression/context keys that must apply next turn: the messaging-gateway
    cache-busting extract plus ``idle_compact_after_seconds``/``tail_mode`` (live-TUI-only keys)."""
    from gateway.run import GatewayRunner
    keys = GatewayRunner._extract_cache_busting_config(cfg)
    # ``custom_providers.context_lengths`` rides along from the cache-busting extract: a per-model
    # custom-provider pin is a first-class context override (same standing as ``model.context_length``),
    # so editing one must re-apply on the next turn without restarting the TUI.
    _context_keys = ("model.context_length", "custom_providers.context_lengths")
    picked = {k: v for k, v in keys.items() if k.startswith("compression.") or k in _context_keys}
    compression = cfg.get("compression") if isinstance(cfg, dict) and isinstance(cfg.get("compression"), dict) else {}
    picked.update({f"compression.{k}": compression.get(k) for k in ("idle_compact_after_seconds", "tail_mode")})
    return tuple(sorted(picked.items()))


def _compressor_ctor_default(name: str, fallback: Any) -> Any:
    """Default read off ContextCompressor.__init__'s REAL signature, so unset-key restoration uses the
    construction path's derivation instead of a hardcoded copy that could drift.

    Unset restoration must go through the same derivation the construction path uses (#94724 review finding
    on #95980) — pulling the default off ``ContextCompressor.__init__`` itself instead of hardcoding copies
    keeps the two from drifting.
    """
    try:
        import inspect
        from agent.context_compressor import ContextCompressor
        default = inspect.signature(ContextCompressor.__init__).parameters[name].default
        return fallback if default is inspect.Parameter.empty else default
    except Exception:
        return fallback


def _default_threshold_tokens_cap():
    """The cap a fresh agent build installs when the key is absent: DEFAULT_CONFIG's
    ``compression.threshold_tokens``. agent_init reads the MERGED config, so "no key in
    config.yaml" installs that default at construction; key removal here must restore the
    same value, or a live session would diverge from a rebuilt one after the first turn
    (#117093). An explicit ``threshold_tokens: null`` stays ratio-only — the key is present,
    so ``.get`` returns it untouched."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    return (DEFAULT_CONFIG.get("compression") or {}).get("threshold_tokens")


def _derived_default_threshold_percent(agent: Any, compression: dict) -> float:
    """Default compaction threshold when ``compression.threshold`` is unset. Mirrors agent_init: ctor
    global default, then per-model resolution (Codex autoraise etc.) via the SAME
    ``_resolve_compression_threshold`` — removing the key restores the model-derived value."""
    try:
        pct = float(_compressor_ctor_default("threshold_percent", 0.50))
    except (TypeError, ValueError):
        pct = 0.50
    try:
        from agent.agent_init import _resolve_compression_threshold
        from agent.auxiliary_client import _compression_threshold_for_model, _is_codex_gpt54_or_gpt55, _is_codex_spark
        model, provider = getattr(agent, "model", "") or "", getattr(agent, "provider", "") or ""
        autoraise_enabled = str(compression.get("codex_gpt55_autoraise", True)).lower() in {"true", "1", "yes"}
        pct, _notice = _resolve_compression_threshold(
            pct, _compression_threshold_for_model(model, provider, allow_codex_gpt55_autoraise=autoraise_enabled),
            model=model, is_codex_autoraise=_is_codex_gpt54_or_gpt55(model, provider) or _is_codex_spark(model, provider),
        )
    except Exception:
        pass
    return pct


# (config key == compressor attr, ctor-default fallback, min_value)
_COMPRESSION_INT_KEYS = (
    ("proactive_prune_tokens", 0, 0),
    ("proactive_prune_min_result_chars", 8000, 200),
    ("proactive_prune_min_reclaim_tokens", 4096, 0),
    ("protect_last_n", 20, 0),
    ("min_tail_user_messages", 1, 1),
)


def _tui_compression_context_part(signature: tuple) -> tuple:
    """The context-window inputs of a compression signature (pins only)."""
    context_keys = ("model.context_length", "custom_providers.context_lengths")
    return tuple((k, v) for k, v in signature if k in context_keys)


def _apply_live_compression_config(agent: Any, cfg: dict | None, *, context_changed: bool = True) -> None:
    """Update a live session's compressor in place from config.yaml. Every adopted key has UNSET semantics:
    a removed key restores the normalized default (or model-derived value) through the construction
    path's own derivation — acting only on PRESENT keys would leave stale values active forever.

    Every adopted key has UNSET semantics (#94724 review finding on the merged #95980): removing a key from
    config.yaml restores the normalized default — or the model-derived value — on the next turn, through the
    same derivation the construction path uses (ContextCompressor ctor defaults read off its real signature,
    the Codex threshold autoraise via ``_resolve_compression_threshold``, context-length re-inference via
    the deferred ``get_model_context_length`` resolution).
    """
    cfg = cfg if isinstance(cfg, dict) else {}
    section = cfg.get("compression")
    compression = section if isinstance(section, dict) else {}
    from agent.agent_init import config_context_length_for_runtime, set_config_context_length
    from agent.native_compaction import apply_live_compaction_settings
    apply_live_compaction_settings(agent, compression)
    # Absence restores the agent_init/config default (0 = disabled).
    with contextlib.suppress(TypeError, ValueError):
        agent.compression_idle_compact_after_seconds = max(0, int(compression.get("idle_compact_after_seconds", 0) or 0))
    cc = getattr(agent, "context_compressor", None)
    if cc is None:
        return
    # tail_mode: unknown/absent values land on the ctor default ("lean"), matching agent_init.
    default_tail = str(_compressor_ctor_default("tail_mode", "lean"))
    mode = str(compression.get("tail_mode", default_tail) or default_tail).strip().lower()
    cc.tail_mode = mode if mode in ("legacy", "lean") else default_tail
    for key, fallback, min_value in _COMPRESSION_INT_KEYS:
        default = int(_compressor_ctor_default(key, fallback))
        raw = compression.get(key, default)
        if key.startswith("proactive_prune_") and raw is not None:
            # agent_init's parser for these keys: a bool is never a count (YAML `true` is not a 1-token trigger).
            from agent.agent_init import _parse_config_int
            raw = _parse_config_int(raw, default)
        with contextlib.suppress(TypeError, ValueError):
            setattr(cc, key, max(min_value, default if raw is None else int(raw or default) if key == "proactive_prune_min_result_chars" else int(raw)))
    with contextlib.suppress(TypeError, ValueError):
        ratio_raw = compression.get("target_ratio", _compressor_ctor_default("summary_target_ratio", 0.20))
        cc.summary_target_ratio = max(0.10, min(float(ratio_raw), 0.80))
    # Absent or invalid shape (agent_init treats both as empty): stale overrides must stop steering.
    raw_thresholds = compression.get("model_thresholds")
    cc.model_thresholds = {
        str(k): float(v) for k, v in raw_thresholds.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    } if isinstance(raw_thresholds, dict) else {}
    # Same scoping rule as construction and the switch path: the pin describes the configured default
    # route, so a session that /model-switched elsewhere must not have it re-applied on a config save
    # (None = absent, invalid, or scoped out). Construction also resolves a route-matching
    # custom_providers pin; the live path gets the fresh table before both lookups. Refresh the table
    # BEFORE the window is resolved: the deferred resolver reads it.
    from hermes_cli.config import get_compatible_custom_providers
    try:
        _custom_providers = get_compatible_custom_providers(cfg)
    except Exception:
        _raw_cp = cfg.get("custom_providers")
        _custom_providers = _raw_cp if isinstance(_raw_cp, list) else []
    agent._custom_providers = _custom_providers
    if hasattr(cc, "custom_providers"):
        cc.custom_providers = _custom_providers or None
    _apply_live_context_window(agent, cc, cfg, context_changed=context_changed)
    # threshold: present value wins; absence derives via the agent_init resolution (default + autoraise).
    # resolve_model_threshold returns ``pct`` unchanged when model_thresholds is empty.
    from agent.context_compressor import resolve_model_threshold
    pct: float | None = None
    if isinstance(compression, dict) and "threshold" in compression:
        with contextlib.suppress(TypeError, ValueError):
            pct = float(compression["threshold"])
    if pct is None:
        pct = _derived_default_threshold_percent(agent, compression)
    cc._config_threshold_percent = cc._configured_threshold_percent = pct
    base = cc._base_threshold_percent = resolve_model_threshold(
        getattr(agent, "model", "") or "", cc.model_thresholds, pct, getattr(agent, "provider", "") or "",
    )
    # The small-context floor is applied the moment the window is known: on an already
    # resolved window here, otherwise inside the deferred resolution (never by resolving
    # an invalidated window during config sync).
    resolved = getattr(cc, "_resolved_context_length", None)
    cc.threshold_percent = (
        cc._effective_threshold_percent(resolved, base) if isinstance(resolved, int) and resolved > 0 else base
    )
    cc.threshold_tokens_cap = cc._coerce_threshold_tokens_cap(
        compression.get("threshold_tokens", _default_threshold_tokens_cap())
    )
    # Invalidate the cached trigger so the next preflight re-derives from percent/window, then the cap.
    cc._threshold_tokens = cc._tail_token_budget = None
    _refresh_primary_runtime_budget(agent, cc, cfg, context_changed=context_changed)


def _invalidate_resolved_context(cc: Any) -> None:
    """Force the deferred resolver to re-derive the window (and its budgets) on next access."""
    cc._resolved_context_length = None
    cc._threshold_tokens = cc._tail_token_budget = cc._max_summary_tokens = None


def _lmstudio_verified_context(agent: Any) -> Any:
    """Read-only LM Studio loaded-context probe (never loads a model); None when not LM Studio."""
    if (getattr(agent, "provider", "") or "").strip().lower() != "lmstudio":
        return None
    from agent.context_pin import verified_lmstudio_context_length
    return verified_lmstudio_context_length(
        getattr(agent, "api_key", None), getattr(agent, "base_url", None),
        str(getattr(agent, "model", "") or ""),
    )


def _apply_live_context_window(agent: Any, cc: Any, cfg: dict, *, context_changed: bool) -> None:
    """Apply the config's context-window intent to the live compressor.

    Configuration INTENT (``agent._config_context_length``) and the EFFECTIVE window
    (``cc._config_context_length`` + the resolved window) are kept separate, as at
    construction: a verified runtime ceiling (LM Studio) clamps the effective window while the
    intent stays the raw pin, so a later deferred resolution cannot resurrect an oversized pin.
    """
    from agent.agent_init import config_context_length_for_runtime, set_config_context_length
    if not context_changed:
        # Only compression settings changed: keep the resolved window and any runtime correction.
        return
    new_ctx = config_context_length_for_runtime(agent, cfg)
    raw_prev = getattr(agent, "_config_context_length", None)
    if new_ctx is not None and new_ctx == raw_prev:
        # The applicable pin did not change: its effective window and runtime clamp still hold.
        return
    provider = (getattr(agent, "provider", "") or "").strip().lower()
    if (new_ctx is None and raw_prev is None and provider != "moa"
            and getattr(cc, "_config_context_length", None) is None):
        # No applicable pin before or after for THIS route: an unrelated route's pin edit
        # (e.g. the primary's while a fallback is live) must not disturb this window.
        return
    previous = getattr(cc, "_resolved_context_length", None)
    if new_ctx is None:
        # Pin removed (or the provider-pin inputs changed with no applicable pin): drop the
        # intent and force re-inference from metadata — MoA and other metadata-resolved windows
        # must re-read the aggregator's pin even when no explicit pin was ever stored.
        set_config_context_length(agent, None)
        if provider == "lmstudio":
            from agent.context_pin import lmstudio_live_context_window
            effective = lmstudio_live_context_window(None, _lmstudio_verified_context(agent), previous)
            cc._config_context_length = effective
            if effective is None:
                _invalidate_resolved_context(cc)
            else:
                with contextlib.suppress(Exception):
                    cc.context_length = effective
            return
        _invalidate_resolved_context(cc)
        return
    # Explicit pin present. Both cached copies carry the intent; the effective window may be
    # clamped by a verified LM Studio runtime ceiling.
    set_config_context_length(agent, new_ctx)
    if provider == "lmstudio":
        from agent.context_pin import lmstudio_live_context_window
        effective = lmstudio_live_context_window(new_ctx, _lmstudio_verified_context(agent), previous)
        cc._config_context_length = effective
        cc.context_length = effective
        return
    with contextlib.suppress(Exception):
        cc.context_length = new_ctx


def _refresh_primary_runtime_budget(agent: Any, cc: Any, cfg: dict, *, context_changed: bool) -> None:
    """Keep a primary-route ``_primary_runtime`` snapshot's context state in step with live config.

    On the primary route the live compressor's state is copied, including a deferred/invalidated
    window (None). While a fallback is active the primary snapshot is updated from configuration
    against the snapshot's own route identity, never from the fallback compressor; a pending
    window is resolved on demand at restore, never during config sync.
    """
    from agent.primary_runtime_snapshot import capture_primary_runtime_context
    rt = getattr(agent, "_primary_runtime", None)
    if not isinstance(rt, dict):
        return
    if capture_primary_runtime_context(agent, cc=cc) is not None:
        return
    if not getattr(agent, "_fallback_activated", False):
        return
    from types import SimpleNamespace
    from agent.agent_init import config_context_length_for_runtime
    from agent.context_pin import (
        lmstudio_live_context_window, verified_lmstudio_context_length,
    )
    route = SimpleNamespace(
        model=str(rt.get("model") or ""), provider=str(rt.get("provider") or ""),
        base_url=str(rt.get("base_url") or ""), api_key=str(rt.get("api_key") or ""),
    )
    provider = (route.provider or "").strip().lower()
    rt["compressor_config_threshold_percent"] = getattr(cc, "_config_threshold_percent", None)
    if not context_changed:
        # Compression-only edit: update threshold configuration without probing the window.
        rt["compressor_threshold_tokens"] = None
        return
    new_intent = config_context_length_for_runtime(route, cfg)
    if new_intent is not None and new_intent == rt.get("config_context_length"):
        return
    rt["config_context_length"] = new_intent
    verified = (
        verified_lmstudio_context_length(route.api_key, route.base_url, route.model)
        if provider == "lmstudio" else None
    )
    if provider == "lmstudio":
        effective = lmstudio_live_context_window(new_intent, verified, rt.get("compressor_context_length"))
        rt["compressor_config_context_length"] = effective
        rt["compressor_context_length"] = effective
    else:
        rt["compressor_config_context_length"] = new_intent
        rt["compressor_context_length"] = new_intent
    rt["compressor_threshold_tokens"] = None


def _sync_agent_compression_with_config(sid: str, session: dict) -> None:
    """Adopt compression.* / model.context_length edits at turn start (messaging gateways rebuild the
    agent on these keys; Desktop/TUI keeps the live compressor, so it must be updated in place).

    Desktop/TUI only synced the model; the live compressor kept the threshold captured at agent creation
    (#95151).
    """
    agent = session.get("agent")
    if agent is None:
        return
    cfg = _load_cfg() or {}
    signature = _tui_compression_config_signature(cfg)
    seen = session.get("config_compression_seen")
    session["config_compression_seen"] = signature
    if signature == seen:
        return
    context_changed = seen is None or _tui_compression_context_part(seen) != _tui_compression_context_part(signature)
    try:
        _apply_live_compression_config(agent, cfg, context_changed=context_changed)
    except Exception as e:
        logger.warning("Could not apply live compression config for %s: %s", sid, e)


def _apply_pending_model_switch(sid: str, session: dict) -> None:
    """Apply a model switch queued (``session["pending_model_switch"]``) while a turn was running. Runs on
    the TURN thread at turn start — nothing in flight — so the in-place swap (client rebuild) is safe. A
    failed switch keeps the current model and never blocks the turn.

    A dropped pick is a warning notice, not an ``error``: clients paint ``error`` as a failed turn
    (Desktop's red retry card under the user's message) while this turn runs normally on the old model.
    The session.info re-sync moves the pill off the pick the session never adopted."""
    pending = session.pop("pending_model_switch", None)
    if not pending or session.get("agent") is None:
        return
    model = pending.get("display_model") or pending["raw"]
    try:
        result = _apply_model_switch(sid, session, pending["raw"], confirm_expensive_model=bool(pending.get("confirm_expensive_model")))
        # Honour the expensive-model confirm: drop the switch rather than spend on a model the user
        # never confirmed.
        if not result.get("confirm_required"):
            return
        detail = result.get("confirm_message") or result.get("warning") or ""
        logger.warning("Queued model switch to %s dropped for session %s: %s", model, sid, detail.split("\n", 1)[0])
        current = getattr(session["agent"], "model", "") or "the current model"
        # One line: the TUI status bar truncates and the Desktop toast collapses newlines. The full
        # guard text comes back in the confirm prompt when the user picks it again.
        text = f"Stayed on {current}: switching to {model} needs confirmation. Pick it again to confirm."
    except Exception as e:
        logger.warning("Queued model switch to %s failed for session %s: %s", model, sid, e)
        text = f"Could not switch model: {e}"
    _emit("notification.show", sid, {
        "text": text.rstrip(), "level": "warn", "kind": "ttl", "ttl_ms": 12000,
        "key": "model_switch.dropped", "id": "model_switch.dropped"})
    _emit_session_info(sid, session)


class CompressionLockHeld(Exception):
    """Raised by _compress_session_history when a concurrent compression_locks row skipped compression."""

    def __init__(self, holder: str | None = None):
        self.holder = holder
        super().__init__(f"Compression lock held: {holder or 'unknown'}")


class CompressionBusy(Exception):
    """Raised by _manual_compress_turn when a turn already holds the session; callers map it to their busy reply."""


@contextlib.contextmanager
def _manual_compress_turn(sid: str, session: dict):
    """Hold the session busy (``running``) for a whole manual compaction: snapshot, LLM summary, commit
    and session-key re-anchor. A prompt.submit arriving meanwhile takes the busy path (demoted to queue
    by ``_session_compression_in_flight``) instead of snapshotting a history version the compaction is
    about to bump, which dropped the turn's reply (#133504). The queued prompt drains on release."""
    with session["history_lock"]:
        if session.get("running"):
            raise CompressionBusy(busy_message("compress", bool(session.get("_manual_compress_active"))))
        if session.get("_closing") or session.get("_finalized"):
            # A queued job (cache-expiry) holding the dict of a chat closed meanwhile (``_pop_session_by_id``
            # sets ``_closing`` as it unregisters it): never summarize or rewrite it.
            raise CompressionBusy("session closed")
        _require_transcript_owner(session)  # the commit archives and rewrites the chat's transcript
        session["running"] = session["_manual_compress_active"] = True
        session.pop("_notif_turn_claim", None)
    try:
        yield
    finally:
        with session["history_lock"]:
            session.pop("_manual_compress_active", None)
            session["running"] = False
        # The compaction emitted session.info with running=true; close that edge or Desktop latches busy.
        _emit_session_info_for_session(sid, session)
        _drain_queued_prompt("__compress__", sid, session)


def _compress_session_history(
    session: dict, focus_topic: str | None = None, approx_tokens: int | None = None,
    before_messages: list | None = None, history_version: int | None = None, trigger: str | None = None,
) -> tuple[int, dict]:
    """Single choke point for all manual-compress routes. ``focus_topic`` is the RAW argument string after
    ``/compress``; the shared core (``agent.conversation_compression_manual``) parses boundary forms
    (``here [N]``, ``up to here``, ``--keep N``) so a partial compress triggers on EVERY route instead of a
    FULL compress focused on the literal text. ``--preview`` returns without touching history."""
    from agent.conversation_compression import finalize_context_engine_compression_notification
    from agent.conversation_compression_manual import (
        AGGRESSIVE_UNSUPPORTED, MIN_MESSAGES, compress_now, parse_compress_args)
    agent = session["agent"]
    # Snapshot under the lock so the LLM-bound compression call does NOT hold history_lock for the
    # request — otherwise prompt.submit etc. block on the dispatcher loop while compaction runs.
    if before_messages is None or history_version is None:
        with session["history_lock"]:
            before_messages, history_version = list(session.get("history", [])), int(session.get("history_version", 0))
    if len(before_messages) < MIN_MESSAGES:
        return 0, _get_usage(agent)
    request = parse_compress_args(focus_topic or "")
    if request.aggressive:
        raise ValueError(AGGRESSIVE_UNSUPPORTED)
    # RPC thread: bind the session cwd, or the boundary prompt rebuild resolves the backend's cwd and
    # persists a prompt every other process then rejects as stale runtime (fresh build, no tools pin).
    tokens = _set_session_context(session.get("session_key") or "", cwd=_session_cwd(session))
    def snapshot_is_current():
        with session["history_lock"]:
            return int(session.get("history_version", 0)) == history_version

    try:
        result = compress_now(agent, before_messages, request, task_id=session.get("session_key") or "default",
                              snapshot_is_current=snapshot_is_current, trigger=trigger)
    finally:
        _clear_session_context(tokens)
    if result.status == "preview":
        return 0, _get_usage(agent)
    # Lock-skipped: raise so callers surface a clear message instead of "No changes from compression".
    if result.status == "lock_skipped":
        raise CompressionLockHeld(result.lock_holder)
    if result.status != "compressed":
        return 0, _get_usage(agent)
    with session["history_lock"]:
        if int(session.get("history_version", 0)) != history_version:
            # External mutation during compaction — drop the result so we don't clobber concurrent edits.
            finalize_context_engine_compression_notification(agent, committed=False)
            return 0, _get_usage(agent)
        session["history"] = result.after_messages
        session["history_version"] = history_version + 1
    return result.removed, _get_usage(agent)


def _sync_session_key_after_compress(
    sid: str, session: dict, *, clear_pending_title: bool = True, restart_slash_worker: bool = True
) -> None:
    """Re-anchor the gateway-side ``session_key`` when _compress_context rotates ``agent.session_id``;
    otherwise approval routing, slash worker, DB lookups and yolo state keep targeting the ended parent.
    ``clear_pending_title``: True for manual /compress (title belongs to the old session), False for
    post-turn auto-compression. ``restart_slash_worker``: False only when the caller manages the worker."""
    agent = session.get("agent")
    new_session_id = getattr(agent, "session_id", None) or ""
    old_key = session.get("session_key", "") or ""
    if not new_session_id or new_session_id == old_key:
        return
    if not _transfer_active_session_slot(sid, session, new_session_id=new_session_id):
        logger.warning(
            "Compression session lease did not re-anchor: sid=%s old_session_id=%s new_session_id=%s",
            sid, old_key, new_session_id,
        )
    # Even if the approval module fails to import, anchor session_key on the continuation id.
    session["session_key"] = new_session_id
    with contextlib.suppress(Exception):
        from approval import gate as approval
        with contextlib.suppress(Exception):
            approval.unregister_gateway_notify(old_key)
        from approval.yolo import transfer_session_yolo
        transfer_session_yolo(old_key, new_session_id)
        with contextlib.suppress(Exception):
            approval.register_gateway_notify(new_session_id, lambda data: _emit_approval_request(sid, data))
    # Invalidate any in-flight ``_drain_queued_prompt`` claim taken under the pre-rotation key: a raced
    # drain must not dispatch on the continuation (its envelope is restored to the queue).
    session["_queued_prompt_generation"] = int(session.get("_queued_prompt_generation", 0)) + 1
    if clear_pending_title:
        session["pending_title"] = None
    if restart_slash_worker:
        with contextlib.suppress(Exception):
            _restart_slash_worker(sid, session)


def register(server) -> None:
    """Publish this module's helpers + handlers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))
