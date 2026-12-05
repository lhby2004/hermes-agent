"""Regression tests for llama.cpp context-rejection routing (t_523d9ba1).

Upstream's rule (#114644) is kept VERBATIM for every endpoint except llama.cpp:
a LOCAL server whose rejection quotes NO measurement of its own, while the request
sits far below the window, means ANOTHER request holds that server's context — so
the turn stays transient/retryable and history is not destroyed.

llama.cpp is the one exception: its 500 form ``Context size has been exceeded.``
quotes nothing AND is not a size verdict (measured 2026-11-29: the identical
40,000-token payload answered 500, then 200 OK on a later send). Skipping
compression there re-sends the SAME payload and reproduces the same failure, so
for a llama.cpp endpoint the unmeasured rejection is compressed like a real
overflow.

Its 400 form ``request (N tokens) exceeds the available context size (M tokens)``
carries the server's own measurement; that number is written back to the token
ledger so the next overflow decision starts from the server's count.

Run: ``python -m pytest tests/agent/test_turn_overflow_llamacpp.py -v``
"""

import logging
from types import SimpleNamespace

import pytest

from agent.model_metadata import parse_llamacpp_measured_rejection
from agent.turn_overflow import _Recovery, _recover_context_length


class _FakeCompressor:
    context_length = 65536


class FakeAgent:
    """Bare minimum of HermesAgent that the overflow-recovery path touches."""

    def __init__(self, api_messages, provider="llamacpp", base_url="http://127.0.0.1:18434/v1"):
        self.context_compressor = _FakeCompressor()
        self.base_url = base_url
        self.provider = provider
        self.model = "Qwen3.8-27B-UD-Q4_K_M"
        self.log_prefix = "test "
        self.api_key = "sk-test"
        self.tools = None
        self.max_tokens = 1
        self.api_messages = api_messages
        self.last_provider_prompt_tokens = None
        self.vprints = []

    def _buffer_vprint(self, *args, **kwargs):
        pass

    def _vprint(self, *args, **kwargs):
        self.vprints.append(args)

    def _flush_status_buffer(self):
        pass

    def _persist_session(self, *args, **kwargs):
        pass

    def _buffer_diagnostic_status(self, *args, **kwargs):
        pass


def _api_messages(n=40):
    # ~300-500 rough-estimate tokens: far below half a 65,536 window.
    return [
        {"role": "user" if i % 2 == 0 else "assistant",
         "content": "Hello, tell me a short fact about the sea. " * 2}
        for i in range(n)
    ]


def _make_st(agent):
    msgs = list(agent.api_messages)
    return _Recovery(
        agent=agent,
        api_messages=agent.api_messages,
        system_message=None,
        effective_task_id=None,
        api_call_count=1,
        max_compression_attempts=2,
        action="fallthrough",
        result=None,
        messages=msgs,
        conversation_history=msgs,
        active_system_prompt=None,
        approx_tokens=400,
        compression_attempts=0,
        provider_overflow_recovery_pending=False,
        is_context_length_error=False,
    )


@pytest.fixture
def caplog_warning(caplog):
    caplog.set_level(logging.WARNING, logger="agent.turn_overflow")
    return caplog


def _no_compression_body(request_tokens, fail_on_timeout=False):
    raise AssertionError("compression must not run on this path")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def test_parse_measured_400_form():
    assert parse_llamacpp_measured_rejection(
        "request (70010 tokens) exceeds the available context size (65536 tokens)"
    ) == (70010, 65536)


def test_parse_measured_other_digit_widths():
    assert parse_llamacpp_measured_rejection(
        "request (4000 tokens) exceeds the available context size (8192 tokens)"
    ) == (4000, 8192)


def test_parse_measured_short_numbers_ignored():
    # \d{4,} guard: sub-1000 numbers never occur in real rejections and must
    # not be mistaken for token counts (same convention as the other parsers).
    assert parse_llamacpp_measured_rejection(
        "request (400 tokens) exceeds the available context size (8192 tokens)"
    ) is None


def test_parse_measured_500_form_is_none():
    assert parse_llamacpp_measured_rejection("Context size has been exceeded.") is None


def test_parse_measured_anthropic_form_is_none():
    # Different provider's measured form: not llama.cpp's, stays out of scope.
    assert parse_llamacpp_measured_rejection("prompt is too long: 233153 tokens > 200000") is None


# ---------------------------------------------------------------------------
# llama.cpp's 500 form (no measurement) → compress + retry, NOT skip
# ---------------------------------------------------------------------------

def test_500_unmeasured_compresses(monkeypatch, caplog_warning):
    agent = FakeAgent(_api_messages())
    st = _make_st(agent)
    monkeypatch.setattr(
        st, "compress_scored_by_tokens",
        lambda request_tokens, fail_on_timeout=False: (None, True, 5000),
    )

    verdict = _recover_context_length(st, SimpleNamespace(), "Context size has been exceeded.")

    assert verdict.action == "break"  # compress + retry, turn survives
    assert "server_form=unmeasured" in caplog_warning.text
    assert "compression=runs" in caplog_warning.text
    assert "Compression retry: request tokens before=" in caplog_warning.text
    # No server measurement → nothing written back to the ledger.
    assert agent.last_provider_prompt_tokens is None


# ---------------------------------------------------------------------------
# llama.cpp's 400 form (measured) → compress, and the server's number is
# written back to the token ledger
# ---------------------------------------------------------------------------

def test_400_measured_compresses_and_writes_back(monkeypatch, caplog_warning):
    agent = FakeAgent(_api_messages())
    st = _make_st(agent)
    monkeypatch.setattr(
        st, "compress_scored_by_tokens",
        lambda request_tokens, fail_on_timeout=False: (None, True, 5000),
    )

    verdict = _recover_context_length(
        st, SimpleNamespace(),
        "request (70010 tokens) exceeds the available context size (65536 tokens)",
    )

    assert verdict.action == "break"
    assert "server_form=measured(70,010)" in caplog_warning.text
    assert "compression=runs" in caplog_warning.text
    # The server's own number now anchors the session token ledger.
    assert agent.last_provider_prompt_tokens == 70010


# ---------------------------------------------------------------------------
# The upstream contract, kept VERBATIM for every OTHER endpoint: a local
# server whose rejection quotes no measurement, with the request far below the
# window, is another request holding the slot — transient + retryable, no
# compression, no auto-reset.
# ---------------------------------------------------------------------------

def test_other_local_server_unmeasured_still_skips(monkeypatch, caplog_warning):
    agent = FakeAgent(
        _api_messages(),
        provider="lmstudio",
        base_url="http://127.0.0.1:1234/v1",
    )
    st = _make_st(agent)
    monkeypatch.setattr(st, "compress_scored_by_tokens", _no_compression_body)

    verdict = _recover_context_length(st, SimpleNamespace(), "Context size has been exceeded.")

    assert verdict.action == "return"
    result = verdict.result
    assert result["failed"] is True
    assert result["failure_reason"] == "server_error"
    assert result["failure_retryable"] is True
    assert not result.get("compression_exhausted")
    text = result["final_response"]
    assert "grown too long" not in text and "/new" not in text
    assert "/retry" in text and "background" in text


def test_other_local_server_measured_still_compresses(monkeypatch, caplog_warning):
    # A server that quotes its own count (4+ digits) is believed over the local
    # estimate — upstream behaviour, unchanged.
    agent = FakeAgent(
        _api_messages(),
        provider="lmstudio",
        base_url="http://127.0.0.1:1234/v1",
    )
    st = _make_st(agent)
    monkeypatch.setattr(
        st, "compress_scored_by_tokens",
        lambda request_tokens, fail_on_timeout=False: (None, True, 5000),
    )

    verdict = _recover_context_length(
        st, SimpleNamespace(), "prompt is too long: 70000 tokens > 65536 maximum",
    )

    assert verdict.action == "break"
    assert "compression=runs" in caplog_warning.text


# ---------------------------------------------------------------------------
# The llama.cpp exception is scoped to the ENDPOINT, not the provider name:
# the same managed server is reached as provider=llamacpp on one agent and
# provider=custom on another (the alias resolves to a custom runtime).
# ---------------------------------------------------------------------------

def test_llamacpp_detected_under_custom_provider_name(monkeypatch, caplog_warning):
    """provider=custom on the managed llama.cpp URL must take the llama.cpp path."""
    agent = FakeAgent(
        _api_messages(),
        provider="custom",
        base_url="http://127.0.0.1:18434/v1",
    )
    st = _make_st(agent)
    monkeypatch.setattr(
        st, "compress_scored_by_tokens",
        lambda request_tokens, fail_on_timeout=False: (None, True, 5000),
    )
    # Offline identification: the managed runtime's own state file names the URL.
    monkeypatch.setattr(
        "hermes_cli.local_runtime.growth.is_managed_endpoint",
        lambda base_url: str(base_url).rstrip("/").endswith("127.0.0.1:18434/v1"),
    )

    verdict = _recover_context_length(st, SimpleNamespace(), "Context size has been exceeded.")

    assert verdict.action == "break"
    assert "compression=runs" in caplog_warning.text


def test_custom_provider_on_other_server_keeps_upstream_skip(monkeypatch, caplog_warning):
    """A custom provider pointing at SOMEONE ELSE's server must not be claimed."""
    agent = FakeAgent(
        _api_messages(),
        provider="custom",
        base_url="http://127.0.0.1:1234/v1",
    )
    st = _make_st(agent)
    monkeypatch.setattr(st, "compress_scored_by_tokens", _no_compression_body)
    monkeypatch.setattr(
        "hermes_cli.local_runtime.growth.is_managed_endpoint",
        lambda base_url: False,
    )

    verdict = _recover_context_length(st, SimpleNamespace(), "Context size has been exceeded.")

    assert verdict.action == "return"
    assert verdict.result["failure_retryable"] is True


# ---------------------------------------------------------------------------
# P1-b: request_tokens calibration against the server's measurement
# ---------------------------------------------------------------------------

def test_request_tokens_server_calibrated():
    agent = FakeAgent(_api_messages())
    st = _make_st(agent)
    raw = st.request_tokens()
    assert raw > 0
    agent.last_provider_prompt_tokens = raw * 3  # would exceed the 2.0x clamp
    calibrated = st.request_tokens()
    assert calibrated == int(raw * 2.0)
    # Stable across calls (scale cached).
    assert st.request_tokens() == calibrated
