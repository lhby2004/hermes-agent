from __future__ import annotations

import functools
import logging
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from tools.connectors.gateway.bridge import NOT_SET_UP, NOT_SET_UP_MESSAGE, SIGN_IN_EXPIRED, UNREACHABLE
from tools.connectors.gateway.names import format_connector_name, is_connector_name, vendor_slug_candidates
from tools.tool_search_catalog import CatalogEntry, _fn, _tokenize

logger = logging.getLogger(__name__)

# One failed connector leg disables the leg for ``failure_cooldown_seconds``. Without this, every
# ``tool_search`` in a turn paid the failure again (and on 2026-11-29 one of them paid it for the
# full 420 s tool deadline, which took the worker's persistence down with it).
_FAILURE_LOCK = threading.Lock()
_LAST_FAILURE: dict[str, Any] = {"at": 0.0, "failure": None, "detail": ""}

_FALLBACK_DEADLINE_SECONDS = 8.0
_FALLBACK_COOLDOWN_SECONDS = 120.0


def _leg_settings() -> tuple[float, float]:
    try:
        from tools.connectors.gateway.config import load_config
        config = load_config()
        return float(config.search_deadline_seconds), float(config.failure_cooldown_seconds)
    except Exception:
        return _FALLBACK_DEADLINE_SECONDS, _FALLBACK_COOLDOWN_SECONDS


def _hosted_search_enabled() -> bool:
    """``False`` = the operator declared there is nothing hosted to search: skip the leg entirely."""
    try:
        from tools.connectors.gateway.config import load_config
        return bool(load_config().hosted_search)
    except Exception:
        return True


def _cached_failure(cooldown: float) -> Optional[str]:
    if cooldown <= 0:
        return None
    with _FAILURE_LOCK:
        failure = _LAST_FAILURE.get("failure")
        at = float(_LAST_FAILURE.get("at") or 0.0)
    if failure and (time.monotonic() - at) < cooldown:
        return str(failure)
    return None


def _remember_failure(failure: Optional[str], cooldown: float, detail: str = "") -> None:
    if cooldown <= 0:
        return
    with _FAILURE_LOCK:
        _LAST_FAILURE.update({"at": time.monotonic(), "failure": failure, "detail": detail[:200]})


def clear_connector_search_cooldown() -> None:
    """Call after a connect/sign-in so the next search asks the gateway again."""
    with _FAILURE_LOCK:
        _LAST_FAILURE.update({"at": 0.0, "failure": None, "detail": ""})


def _run_bounded(fn: Callable[[], Any], seconds: float) -> Any:
    """Run ``fn`` with a hard wall-clock bound.

    The connector leg is one synchronous call whose HTTP part is bounded but whose availability,
    identity and token-mint calls in front of it are not. A daemon thread lets the caller return at
    the deadline; the orphaned call finishes under its own HTTP timeouts and is discarded.
    """
    if not seconds or seconds <= 0:
        return fn()
    box: dict[str, Any] = {}

    def _target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # handed to the caller's thread
            box["error"] = exc

    thread = threading.Thread(target=_target, name="connector-leg", daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f"connector leg exceeded {seconds:.0f}s")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def connections_in_scope(tool_defs: Iterable[dict[str, Any]]) -> bool:
    return any(_fn(td).get("name") == "manage_connections" for td in tool_defs)


def connectors_unavailable(failure: str, *, verb: str,
                           names: Optional[list[str]] = None) -> dict[str, Any]:
    if failure == NOT_SET_UP:
        from tools.connectors.gateway.config import guest_setup_failure

        hint = (f"{NOT_SET_UP_MESSAGE} Hosted apps (Gmail, Calendar, Notion and more) are then searchable. "
                "If the request is better served by the tools above, use those instead.")
        if last_failure := guest_setup_failure():
            hint += f" The last attempt failed, so tell the user before retrying: {last_failure}"
        field: dict[str, Any] = {"status": NOT_SET_UP, "hint": hint}
        if names:
            field["names"] = names
        return field
    hint = (f"Hosted connector tools could not be {verb} right now. "
            "Do not conclude the app is missing.")
    if failure == SIGN_IN_EXPIRED:
        hint += " The user must sign in to Nous again."
    field = {"status": "unavailable", "reason": failure, "hint": hint}
    if names:
        field["names"] = names
    return field


def _connector_entry(name: str, connector: str, slug: str, schema: dict[str, Any]) -> CatalogEntry:
    description = str(schema.get("description") or "")
    from tools.connectors.gateway.files import model_parameters

    parameters = model_parameters(name, schema.get("input_schema"))
    tool_def = {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters}}
    text = f"{connector} {slug.replace('_', ' ')} {description}"
    return CatalogEntry(name=name, description=description, schema=tool_def,
                        source="connectors", source_name=connector, _tokens=_tokenize(text))


def connector_entries_by_group(
    queries: list[str],
    connector_search: Optional[Any] = None,
    call: Optional[Any] = None,
) -> tuple[list[list[CatalogEntry]], Optional[str]]:
    per_query: list[list[CatalogEntry]] = [[] for _ in queries]
    if not _hosted_search_enabled():
        return per_query, None
    # The cooldown is a property of the hosted gateway, never of an injected search: a caller that
    # passes its own ``connector_search`` (tests, eval harnesses) gets a plain, uncached call.
    cached_scope = connector_search is None
    deadline_s, cooldown_s = _leg_settings()
    cached = _cached_failure(cooldown_s) if cached_scope else None
    if cached:
        logger.debug("connector search skipped: previous failure %s is still in its cooldown", cached)
        return per_query, cached
    try:
        if connector_search is None:
            from tools.connectors.gateway.bridge import connector_search_hits

            connector_search = functools.partial(connector_search_hits, call=call)
        leg = _run_bounded(lambda: connector_search([{"use_case": q} for q in queries]), deadline_s)
        if leg.failure:
            if cached_scope:
                _remember_failure(leg.failure, cooldown_s)
            return per_query, leg.failure
        hits = leg.payload or {}
        schemas = hits.get("schemas")
        groups = hits.get("results")
        if not isinstance(schemas, dict) or not isinstance(groups, list):
            failure = UNREACHABLE if hits else None
            if failure and cached_scope:
                _remember_failure(failure, cooldown_s)
            return per_query, failure
        for position, group in enumerate(groups[: len(queries)]):
            if not isinstance(group, dict):
                continue
            echoed = group.get("use_case")
            if isinstance(echoed, str) and echoed and echoed != queries[position]:
                continue
            slugs = group.get("tools") if isinstance(group.get("tools"), list) else []
            picked: dict[str, tuple[str, CatalogEntry]] = {}
            for slug in slugs:
                schema = schemas.get(slug)
                if not isinstance(schema, dict) or not schema.get("connector"):
                    continue
                # Gateway policy matches normalized lowercase connector slugs; tool slugs stay verbatim.
                slug = str(slug)
                connector = str(schema["connector"]).lower()
                name = format_connector_name(connector, slug)
                prior = picked.get(name)
                if prior is not None and prior[0] != slug:
                    # Keep the slug this composed name resolves to; its twin would execute differently.
                    reaches = vendor_slug_candidates(connector, name.split("__", 2)[2])[0]
                    logger.warning("connector %s: vendor slugs %s and %s both compose to %s, which reaches %s",
                                   connector, prior[0], slug, name, reaches)
                    if slug != reaches:
                        continue
                elif prior is not None:
                    continue
                picked[name] = (slug, _connector_entry(name, str(schema["connector"]), slug, schema))
            per_query[position] = [entry for _, entry in picked.values()]
    except TimeoutError as exc:
        # The leg outlived its deadline: degrade to local-only results, never hold the tool call.
        logger.warning("connector search leg did not answer within its deadline (%s); local results only", exc)
        if cached_scope:
            _remember_failure(UNREACHABLE, cooldown_s, detail=str(exc))
        return [[] for _ in queries], UNREACHABLE
    except Exception:
        logger.warning("connector search merge failed (D32)", exc_info=True)
        if cached_scope:
            _remember_failure(UNREACHABLE, cooldown_s)
        return [[] for _ in queries], UNREACHABLE
    return per_query, None


def remote_schemas_for(
    names: list[str],
    current_tool_defs: list[dict[str, Any]],
    connector_describe: Optional[Any] = None,
    call: Optional[Any] = None,
) -> tuple[dict[str, dict[str, Any]], Optional[str]]:
    connector_names = [n for n in names if is_connector_name(n)]
    if not connector_names or not connections_in_scope(current_tool_defs):
        return {}, None
    if not _hosted_search_enabled():
        return {}, None
    cached_scope = connector_describe is None
    deadline_s, cooldown_s = _leg_settings()
    cached = _cached_failure(cooldown_s) if cached_scope else None
    if cached:
        return {}, cached
    try:
        if connector_describe is None:
            from tools.connectors.gateway.bridge import connector_describe as describe

            connector_describe = functools.partial(describe, call=call)
        leg = _run_bounded(lambda: connector_describe(connector_names), deadline_s)
        if leg.failure:
            if cached_scope:
                _remember_failure(leg.failure, cooldown_s)
            return {}, leg.failure
        tools = leg.payload.get("tools")
        if isinstance(tools, dict):
            return tools, None
        failure = UNREACHABLE if leg.payload else None
        if failure and cached_scope:
            _remember_failure(failure, cooldown_s)
        return {}, failure
    except TimeoutError as exc:
        logger.warning("connector describe leg did not answer within its deadline (%s)", exc)
        if cached_scope:
            _remember_failure(UNREACHABLE, cooldown_s, detail=str(exc))
        return {}, UNREACHABLE
    except Exception:
        logger.warning("connector describe merge failed (D32)", exc_info=True)
        if cached_scope:
            _remember_failure(UNREACHABLE, cooldown_s)
        return {}, UNREACHABLE
