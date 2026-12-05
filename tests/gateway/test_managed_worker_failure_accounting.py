"""A managed worker that dies must say WHERE, and settle as a FAILED turn instead of 'unknown'.

Four runs of t_d69f3a4b died with ``api_call_count = 0``, an empty ``worker_result.last_output``
and an ``execution unknown`` receipt that spent the card's whole retry budget. These pin the fix on
both sides of the pipe:

* the worker's report (``agent/managed_worker.py``): a detail frame naming the frame that broke,
  redacted and bounded, then the accepted path's FAILED result frame — never a bare error frame;
* the owner's reading (``gateway/session_managed_worker.py``): log that detail always, but let it
  settle as a failed turn only when the worker had already said 'ready' — a death before that ran
  no turn and is a loss (``unknown``), the reading upstream 4bbbb90f fixed in the same commit.
"""
import json
import logging
import threading

import pytest

from agent import managed_worker as mw


def _boom():
    raise RuntimeError('boom with sk-secret-123 and launch-key-abc in it')


def _failure():
    """The RuntimeError raised inside ``_boom``, keeping its traceback."""
    try:
        _boom()
    except RuntimeError as exc:
        return exc


class _Channel:
    def __init__(self):
        self.frames = []

    def send(self, kind, **payload):
        self.frames.append({'type': kind, **payload})


class _ClosedChannel:
    def send(self, kind, **payload):
        raise BrokenPipeError('channel closed')


class _Controls:
    """The owner's error-card ack ('finish') already arrived, so nothing waits 30 s here."""

    def __init__(self):
        self.finish = threading.Event()
        self.finish.set()


class _Store:
    def __init__(self):
        self.finish_calls = 0

    def finish(self):
        self.finish_calls += 1


def _frame(**extra):
    return {'policy': {'kanban_json': json.dumps({'task_id': 't', 'run_id': 7, 'db': 'unused'})},
            'api_key': 'sk-secret-123', 'launch_key': 'launch-key-abc', **extra}


# ---- worker side: what broke, where ------------------------------------------------------------


def test_the_failure_names_the_frame_that_actually_broke():
    detail = mw._failure_detail(_frame(), _failure())
    assert detail['phase'].endswith('in _boom'), detail['phase']
    assert detail['exc_type'] == 'RuntimeError'
    assert 'boom' in detail['exc_msg']


def test_the_failure_detail_carries_no_key_of_this_worker():
    detail = mw._failure_detail(_frame(), _failure())
    travelled = detail['exc_msg'] + detail['traceback']
    assert 'sk-secret-123' not in travelled
    assert 'launch-key-abc' not in travelled


def test_the_failure_detail_is_bounded():
    try:
        raise RuntimeError('x' * (mw.FAILURE_MESSAGE_CHARS * 3))
    except RuntimeError as exc:
        detail = mw._failure_detail(_frame(), exc)
    assert len(detail['exc_msg']) <= mw.FAILURE_MESSAGE_CHARS
    assert len(detail['traceback']) <= mw.FAILURE_TRACE_CHARS


# ---- worker side: how the owner hears about it -------------------------------------------------


def test_a_failed_worker_reports_a_failed_turn_and_books_the_attempt(monkeypatch):
    """The three frames, in order, and the card's own account of the run: exit 1 with a reason."""
    booked = []
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, '_record_worker_result',
                        lambda context, code, text: booked.append((context, code, text)))
    channel = _Channel()
    store = _Store()
    assert mw._report_failure(_frame(), channel, _Controls(), store, _failure()) is True

    assert [f['type'] for f in channel.frames] == ['error', 'result', 'finished']
    assert channel.frames[0]['phase'].endswith('in _boom')  # the owner logs this one
    result = channel.frames[1]['result']
    assert result['failed'] is True and result['completed'] is False
    assert result['api_calls'] == 0 and 'in _boom' in result['error']
    assert result['failure_reason'] == 'host_error'
    assert store.finish_calls == 1
    assert booked and booked[0][1] == 1 and 'in _boom' in booked[0][2]


def test_the_report_is_not_a_provider_verdict(monkeypatch):
    """A dead local worker is Hermes-side. The reason must be a site failure code that lands on the
    gateway layer: an invented code falls back to the provider layer, and Desktop then offers
    'Switch provider' for a crash that changing models cannot fix.
    """
    from agent.error_surface import LAYER_GATEWAY, build_error_surface_from_result
    from agent.turn_failure_copy import SITE_FAILURE_CODES
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, '_record_worker_result', lambda *a, **k: None)
    channel = _Channel()
    mw._report_failure(_frame(), channel, _Controls(), _Store(), _failure())
    result = channel.frames[1]['result']
    assert result['failure_reason'] in SITE_FAILURE_CODES, result['failure_reason']
    surface = build_error_surface_from_result(result)
    assert surface is not None, 'a failed managed worker must still map to an error surface'
    assert surface['layer'] == LAYER_GATEWAY, surface
    assert surface['code'] == result['failure_reason']
    assert surface['retryable'] is False


def test_the_owner_accepts_that_frame_as_a_result(monkeypatch):
    """What the owner's frame loop does with it: a result, so the attempt settles terminal."""
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, '_record_worker_result', lambda *a, **k: None)
    channel = _Channel()
    mw._report_failure(_frame(), channel, _Controls(), _Store(), _failure())
    accepted, usage = mw.accept_result(channel.frames[1]['result'])
    assert accepted['failed'] is True and accepted['error']
    assert usage == {}  # not one token was spent: the run died before its first model call


def test_an_unreportable_failure_keeps_the_old_error_frame_path(monkeypatch):
    """Nothing was delivered, so main()'s bare error frame must still own the exit (fenced by the
    owner as a loss): _report_failure reports that it could not speak."""
    from gateway import session_kanban
    monkeypatch.setattr(session_kanban, '_record_worker_result', lambda *a, **k: None)
    assert mw._report_failure(_frame(), _ClosedChannel(), _Controls(), _Store(), _failure()) is False


def test_a_failed_result_settles_the_turn_failed_not_unknown():
    """The accounting the whole fix rests on: outcome comes from the result's own ``failed`` flag."""
    from gateway.session_results import prepare_result
    row = {'admission_id': 'a', 'generation': 1, 'payload': {}}
    stored = {'result': {'final_response': '', 'failed': True, 'completed': False,
                         'error': 'managed worker failed in x:1 in f: RuntimeError: boom',
                         'api_calls': 0}, 'usage': {}}
    outcome, _ = prepare_result(row, '', 'completed', stored)
    assert outcome == 'failed'


# ---- owner side: the frame is the only witness on disk -----------------------------------------


def test_the_owner_logs_the_detail_frame(caplog):
    from gateway import session_managed_worker as smw
    frame = {'type': 'error', 'reason': 'managed_worker_failed',
             'phase': 'managed_worker.py:509 in execute', 'exc_type': 'RuntimeError',
             'exc_msg': 'kaboom', 'traceback': 'Traceback (most recent call last): ... kaboom'}
    with caplog.at_level(logging.WARNING, logger='gateway.session_managed_worker'):
        assert smw._log_worker_failure(frame) is True
    assert 'managed_worker.py:509 in execute' in caplog.text
    assert 'kaboom' in caplog.text


def test_a_bare_error_frame_is_still_a_loss():
    """No detail: the worker never got as far as describing itself, so the owner keeps the old
    refusal path (the loss that the dispatcher must see as 'not started')."""
    from gateway import session_managed_worker as smw
    assert smw._log_worker_failure({'type': 'error', 'reason': 'managed_worker_failed'}) is False


def test_the_detail_frame_is_not_logged_as_a_raw_secret(caplog):
    from gateway import session_managed_worker as smw
    frame = {'type': 'error', 'reason': 'managed_worker_failed', 'phase': 'x.py:1 in f',
             'exc_type': 'RuntimeError', 'exc_msg': 'key sk-live-abcdef0123456789 leaked',
             'traceback': 'Traceback ... sk-live-abcdef0123456789'}
    with caplog.at_level(logging.WARNING, logger='gateway.session_managed_worker'):
        assert smw._log_worker_failure(frame) is True
    assert 'sk-live-abcdef0123456789' not in caplog.text


# ---- owner side: 'ready' decides failed turn vs loss -------------------------------------------


def _detail_frame():
    """What a worker that died constructing its agent sends: agent_init refusing a small window."""
    return {'type': 'error', 'reason': 'managed_worker_failed',
            'phase': 'agent_init.py:1902 in _enforce_minimum_context', 'exc_type': 'ValueError',
            'exc_msg': 'Model lineage has a context window of 32,000 tokens, below 64,000',
            'traceback': 'Traceback (most recent call last): ... _enforce_minimum_context'}


def test_a_failure_before_ready_is_a_loss_though_it_reports_detail(caplog):
    """Construction failures report, but no turn ran: upstream 4bbbb90f books them 'unknown'.
    The owner logs the detail and refuses the settlement instead of taking the failed result."""
    from gateway import session_managed_worker as smw
    with caplog.at_level(logging.WARNING, logger='gateway.session_managed_worker'):
        assert smw._error_frame_settles_turn(_detail_frame(), started=False) is False
        assert smw._log_worker_failure(_detail_frame()) is True  # the detail still reaches agent.log
    assert 'agent_init.py:1902 in _enforce_minimum_context' in caplog.text


def test_the_same_detail_after_ready_is_the_failed_turn_the_worker_reports():
    """A turn ran, so the failed result frame that follows settles it terminal — not 'unknown'."""
    from gateway import session_managed_worker as smw
    assert smw._error_frame_settles_turn(_detail_frame(), started=True) is True


def test_a_bare_error_frame_is_a_loss_on_both_sides_of_ready():
    """No detail: the worker died unable to describe itself, whatever it said before — a loss."""
    from gateway import session_managed_worker as smw
    bare = {'type': 'error', 'reason': 'managed_worker_failed'}
    assert smw._error_frame_settles_turn(bare, started=True) is False
    assert smw._error_frame_settles_turn(bare, started=False) is False
