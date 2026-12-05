"""Per-provider request admission invariants (``max_in_flight`` only)."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future

import pytest

from agent import llm_concurrency, relay_llm
from hermes_cli import config as config_module
from hermes_constants import reset_hermes_home_override, set_hermes_home_override


@pytest.fixture
def providers(monkeypatch):
    def configure(entries: dict) -> None:
        monkeypatch.setattr(config_module, "load_config_readonly", lambda: {"providers": entries})

    llm_concurrency._reset_provider_limiters()
    yield configure
    llm_concurrency._reset_provider_limiters()


def _spawn(fn, *args, **kwargs) -> Future:
    """Run ``fn`` on a daemon thread, so a regression that deadlocks fails on a timeout, not a hang."""
    future: Future = Future()

    def run() -> None:
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=run, daemon=True).start()
    return future


class _Physical:
    """Counts provider requests that are open at the same time."""

    def __init__(self) -> None:
        self.active = self.max_active = 0
        self._lock = threading.Lock()

    def enter(self) -> None:
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)

    def exit(self) -> None:
        with self._lock:
            self.active -= 1


class _ProviderStream:
    def __init__(self, physical: _Physical, *, fail_after: int | None) -> None:
        physical.enter()
        self._physical, self._fail_after, self._sent, self._open = physical, fail_after, 0, True

    def __iter__(self):
        return self

    def __next__(self):
        if self._fail_after is not None and self._sent >= self._fail_after:
            raise ConnectionError("provider dropped the stream")
        if self._sent >= 2:
            raise StopIteration
        self._sent += 1
        return f"chunk-{self._sent}"

    def close(self) -> None:
        if self._open:
            self._open = False
            self._physical.exit()


def _nested(callback):
    return relay_llm.execute({}, lambda _r: callback(), name="openrouter", model_name="m", session_id="")


def test_unlimited_by_default(providers):
    """No ``max_in_flight`` configured: no gate, so nothing queues (the pre-landing behaviour)."""
    providers({})
    physical = _Physical()
    assert llm_concurrency.provider_has_limit("openrouter") is False
    started = threading.Barrier(2)

    def request(_request):
        physical.enter()
        try:
            started.wait(timeout=5)  # both requests must be open at once, or this times out
            return "ok"
        finally:
            physical.exit()

    futures = [_spawn(relay_llm.execute, {}, request, name="openrouter", model_name="m", session_id="")
               for _ in range(2)]
    assert [future.result(timeout=5) for future in futures] == ["ok", "ok"]
    assert physical.max_active == 2


@pytest.mark.parametrize("lazy", [False, True], ids=["eager", "lazy"])
@pytest.mark.parametrize("stream_end", ["exhausted", "aborted", "failed"])
def test_max_in_flight_bounds_requests_and_streams_without_leaking(providers, stream_end, lazy, tmp_path):
    providers({"openrouter": {"max_in_flight": 1}})
    physical = _Physical()
    queued_entered = threading.Event()

    def open_stream(_request):
        return _ProviderStream(physical, fail_after=1 if stream_end == "failed" else None)

    def lazy_shim(request):
        # Opens and closes its one provider request through nested same-provider calls,
        # on first pull and on teardown: both are that stream's request.
        stream = _nested(lambda: open_stream(request))
        try:
            yield from stream
        finally:
            _nested(stream.close)

    held = relay_llm.stream(
        {}, lazy_shim if lazy else open_stream,
        name="openrouter", model_name="primary", session_id="", finalizer=dict,
    )

    def queued_call(_request):
        physical.enter()
        try:
            queued_entered.set()
            # A same-provider call nested inside a request is that request: it must not self-deadlock.
            return relay_llm.execute({}, lambda _r: "nested", name="openrouter", model_name="m", session_id="")
        finally:
            physical.exit()

    class InterruptedCaller:
        _interrupt_requested = False
        dispatched = False

        def call(self, _request):
            self.dispatched = True

    interrupted = InterruptedCaller()

    queued = _spawn(
        relay_llm.execute, {}, queued_call, name="openrouter", model_name="aux", session_id="",
        metadata={"call_role": "auxiliary:title_generation"},
    )
    waiter = _spawn(
        relay_llm.execute, {}, interrupted.call, name="openrouter", model_name="m", session_id="")
    # Other providers are not queued behind this budget.
    assert relay_llm.execute({}, lambda _r: "other", name="anthropic", model_name="m", session_id="") == "other"
    # Nor is another profile multiplexed into this process (A -> B -> A: A's budget is still held).
    def in_profile_b():
        token = set_hermes_home_override(tmp_path / "profile-b")
        try:
            return relay_llm.execute({}, lambda _r: "profile-b", name="openrouter", model_name="m", session_id="")
        finally:
            reset_hermes_home_override(token)

    assert _spawn(in_profile_b).result(timeout=5) == "profile-b"
    assert not queued_entered.is_set()

    interrupted._interrupt_requested = True
    with pytest.raises(InterruptedError):
        waiter.result(timeout=5)
    assert not interrupted.dispatched
    assert not queued_entered.is_set()

    assert _spawn(next, held).result(timeout=5) == "chunk-1"
    if stream_end == "exhausted":
        assert _spawn(list, held).result(timeout=5) == ["chunk-2"]
    elif stream_end == "aborted":
        _spawn(held.close).result(timeout=5)
    else:
        with pytest.raises(ConnectionError):
            _spawn(next, held).result(timeout=5)

    assert queued.result(timeout=5) == "nested"

    # Nothing leaked: a fresh request is admitted straight away.
    fresh = _spawn(relay_llm.execute, {}, lambda _r: "fresh", name="openrouter", model_name="m", session_id="")
    assert fresh.result(timeout=5) == "fresh"
    assert physical.max_active == 1
    assert physical.active == 0


def test_retry_admitted_before_its_attempt_and_not_counted_as_silence(providers):
    """A retry is a new physical request: admitted ahead of the attempt, and the queueing is
    not read as provider silence by the real stall monitor."""
    import run_agent
    from agent import chat_completion_helpers

    providers({"openrouter": {"max_in_flight": 1}})
    agent = run_agent.AIAgent(
        api_key="k", base_url="https://openrouter.ai/api/v1", model="m", provider="openrouter",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=[], max_iterations=1,
    )
    streaming = chat_completion_helpers._StreamingCall(agent, {"model": "m", "messages": []}, None)
    streaming._stream_stale_timeout = 0.5
    streaming._call_done = threading.Event()
    stale_kills: list[float] = []
    streaming._kill_stale_stream = stale_kills.append
    monitor = threading.Thread(target=streaming._monitor_loop, daemon=True)
    monitor.start()
    try:
        with llm_concurrency.prepaid_provider_slot("openrouter"):
            first_attempt = llm_concurrency.acquire_provider_slot("openrouter")
            threading.Timer(1.5, first_attempt.release).start()
            streaming._readmit_retry()  # queued ~1.5 s against a 0.5 s stale threshold
            assert stale_kills == []
            time.sleep(1.2)  # admitted, and the provider never answers: the threshold must now elapse
            assert stale_kills
    finally:
        streaming._call_done.set()
        monitor.join(timeout=5)
