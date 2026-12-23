"""``@`` references of one turn: expanded once, in the session's workspace, on the text the model reads.

The inbound prepare step, the classic CLI's API-only text (``cli_turn_v1.api_text``: voice prefix,
model-switch and skills notes) and managed workers (``--safe-mode`` / ``--ignore-user-config``,
which never pass the inbound step) all expand here. A local session's refusal is the turn's reply:
its adapter delivers through settlement, so a side ``send`` would never reach the viewer.
"""
import logging
import os
from contextlib import suppress
from functools import partial
from pathlib import Path

from gateway.config import Platform

logger = logging.getLogger(__name__)


async def expand_references(text, *, cwd, context_length, plugins=True, own_home=None):
    """``(text, refusal)``: the expanded text, or the refusal when the injection was refused. A failed
    expansion leaves the text as typed. ``own_home`` refuses other profiles' files."""
    from agent.i18n import t
    try:
        from agent.context_references import preprocess_context_references_async
        expand = partial(preprocess_context_references_async, cwd=cwd, context_length=context_length, allowed_root=cwd,
                         own_home=own_home)
        result = await (expand(text) if plugins else expand(text, plugins=False))
    except Exception as exc:
        logger.warning("@ context reference expansion failed: %s", exc, exc_info=True)
        return text, None
    if result.blocked:
        return text, "\n".join(result.warnings) or t("gateway.notify.context_injection_refused")
    return (result.message if result.expanded else text), None


def _inbound_cwd(runner, source):
    from gateway.session_policy import policy_for_source
    try:
        from terminal_backends.terminal_scope import terminal_env
    except ImportError:
        terminal_env = os.environ.get
    # A local session's references resolve in ITS workspace: this runs before the turn binds
    # the policy scope, so TERMINAL_CWD is still the daemon's own.
    if (policy := policy_for_source(runner, source)) is not None:
        return policy.cwd
    return terminal_env("TERMINAL_CWD", os.path.expanduser("~"))


async def inbound_references(runner, source, session_key, text):
    """``expand_references`` for an inbound turn: a local session's policy cwd, else the terminal cwd.
    A turn confined to its own profile (the ``session_search`` rule) cannot attach another profile's
    files (#157590). A local session's policy is not bound yet here, so its frozen one is judged."""
    try:
        from gateway.session_policy import policy_for_source
        from hermes_constants import get_hermes_home
        from tools.session_search_tool import _cross_profile_reads_confined
        cwd = _inbound_cwd(runner, source)
        own_home = get_hermes_home() if _cross_profile_reads_confined(policy_for_source(runner, source)) else None
        context_length = await runner._inbound_model_context_length(source, session_key)
    except Exception as exc:
        logger.warning("@ context reference expansion failed: %s", exc, exc_info=True)
        return text, None
    if not (isinstance(context_length, int) and not isinstance(context_length, bool) and context_length > 0):
        # Unknown capacity: refuse parsed references; plain text with an incidental '@' proceeds.
        from agent.context_references import parse_context_references
        if parse_context_references(text):
            from agent.i18n import t
            return text, t("gateway.notify.context_injection_refused")
        return text, None
    return await expand_references(text, cwd=cwd, context_length=context_length, own_home=own_home)


async def authored_reference_context(runner, event, source, session_key, message_text):
    """Return rendered sender text and its attached context separately, or None on refusal.
    Never expand generated notes, transcripts or quoted messages."""
    from gateway.session_cli_turn import cli_turn, rebind_api_text
    api_text = cli_turn(event.message_id).get('api_text')
    authored = event.text or ""
    target = authored if api_text is None else api_text
    if "@" not in target:
        return message_text, ""
    if source.platform == Platform.LOCAL:
        expanded, refusal = await inbound_references(runner, source, session_key, target)
        if refusal is not None:
            event._gateway_turn_refusal = refusal
            return None
    elif (expanded := await runner._expand_inbound_context_references(source, session_key, target)) is None:
        return None
    if api_text is not None:
        rebind_api_text(event.message_id, expanded)
    if expanded == target:
        return message_text, ""
    from agent.context_references import parse_context_references, render_reference_chips
    rendered = render_reference_chips(target, parse_context_references(target))
    # Keep CLI-only prefixes out of the stored row and leave any pending voice prefix untouched.
    if authored and message_text.endswith(authored):
        sender = rendered if api_text is None else render_reference_chips(authored, parse_context_references(authored))
        message_text = message_text.removesuffix(authored) + sender
    return message_text, expanded.removeprefix(rendered.lstrip())


async def managed_turn_text(authority, row, policy):
    """``(text, refusal)`` for a managed worker's admitted text, expanded against the session's
    workspace. Built-in kinds only for a bypass session, which loads no plugins; the context
    ceiling is the policy route's effective one (route-scoped pin + verified LM Studio clamp),
    never the daemon's ambient model/credentials and never the profile file a bypass session
    must not read. ``None`` text means the admitted text as committed."""
    text = (row.get('payload') or {}).get('text')
    if not isinstance(text, str) or "@" not in text:
        return None, None
    try:
        import asyncio
        from types import SimpleNamespace
        from agent.agent_init import config_context_length_for_runtime
        from agent.context_pin import context_reference_ceiling
        from gateway.session_policy import route_launch_key
        from gateway.session_worker_construct import route_runtime
        own_home = _managed_own_home(authority, policy)
        config, model = policy.effective(authority)
        context_length = None
        try:
            runtime, fallback_entry = route_runtime(
                policy, config, model, route_launch_key(authority, policy, config),
            )
        except Exception:
            runtime, fallback_entry = None, True
        if isinstance(runtime, dict) and fallback_entry is None:
            provider = str(runtime.get("provider") or policy.provider or "")
            base_url = str(runtime.get("base_url") or policy.base_url or "")
            api_key = runtime.get("api_key") or ""
            route = SimpleNamespace(model=str(model or ""), provider=provider, base_url=base_url)
            pinned = config_context_length_for_runtime(route, config)
            # Ordinary metadata probes stay credential-free; only native LM Studio verification
            # may use the route-bound launch credential for its exact endpoint.
            probe_key = api_key if isinstance(api_key, str) and provider.strip().lower() == "lmstudio" else ""
            context_length = await asyncio.to_thread(
                context_reference_ceiling, route.model,
                provider=provider, base_url=base_url, api_key=probe_key,
                config_context_length=pinned,
            )
    except Exception as exc:
        logger.warning("@ context reference expansion failed: %s", exc, exc_info=True)
        return text, None
    if not (isinstance(context_length, int) and not isinstance(context_length, bool) and context_length > 0):
        # Unknown capacity: a bypass session cannot consult the profile file/ambient creds to
        # establish a loaded window, so parsed references are refused.
        from agent.context_references import parse_context_references
        if parse_context_references(text, plugins=not policy.ignore_user_config):
            from agent.i18n import t
            return text, t("gateway.notify.context_injection_refused")
        return text, None
    return await expand_references(text, cwd=policy.cwd, context_length=context_length,
                                   plugins=not policy.ignore_user_config, own_home=own_home)


def _managed_own_home(authority, policy):
    """The owning profile's home when its managed turn is confined (#157590), else None. Judged with
    the owner's scope bound (its home only: no secrets, no terminal policy): nothing binds it this
    early, and the launch home would read as the default profile."""
    from agent.runtime_scope import bind_state, scope_for_profile
    from tools.session_search_tool import _cross_profile_reads_confined
    owner = Path(str(authority.profile_id))
    with bind_state(scope_for_profile(owner), secrets={}, terminal=False):
        return owner if _cross_profile_reads_confined(policy) else None


def refused_turn_result(row, refusal):
    """A turn that never ran because its references were refused: the refusal is its answer, and a
    finite (``chat -q`` / ``-z``) prompt fails with it, as ``execute_admission`` settles a notice."""
    if row['payload'].get('finite') is True:
        return {'final_response': '', 'messages': [], 'failed': True, 'completed': False, 'error': refusal}
    return {'final_response': refusal, 'messages': []}
