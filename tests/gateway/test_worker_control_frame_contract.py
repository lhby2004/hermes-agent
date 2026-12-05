"""The ``approval`` / ``clarify`` control frames: one contract for both sides.

The owner validates these frames strictly (they are an authorization path) and the
worker builds them. These tests drive the worker's own construction into the owner's
own validator, so a field added on one side alone fails here instead of failing
silently at runtime, and a refusal names the keys that differ without echoing any
frame value.
"""
from __future__ import annotations

import io
import threading
from types import SimpleNamespace

import pytest

from agent.frame_contract import (APPROVAL, APPROVAL_DATA_FIELDS, APPROVAL_FRAME_FIELDS,
                                  CLARIFY, CLARIFY_FRAME_FIELDS, approval_payload)
from agent.managed_worker import WorkerControls
from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_managed_worker import _prompt_frame
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

APPROVAL_DATA = {
    'request_id': 'w-approval-1', 'command': 'rm -rf build', 'description': 'dangerous',
    'allow_session': True, 'allow_permanent': False, 'smart_denied': False, 'edit': None,
}
REF = SimpleNamespace(session_id='s')
SECRET = 'S3CRET-VALUE-9d3f'


@pytest.fixture()
def owner(tmp_path):
    persistence = storage_handle(tmp_path)
    seed_session(persistence, 's', 'test')
    epoch = persistence.runtime.begin_epoch(instance_id='current')
    authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id='bot',
                                 instance_id='current', epoch=epoch, persistence=persistence)
    authority.sessions['s'] = LiveSession(None, 'route')
    persistence.admissions.admit(epoch=epoch, principal_id='bot:alpha', session_id='s',
                                 request_id='turn', payload={'text': 'go'})
    generation = persistence.admissions.claim(epoch=epoch, session_id='s').generation
    yield SimpleNamespace(authority=authority, live=authority.sessions['s'], generation=generation)


@pytest.fixture()
def acked(monkeypatch):
    from approval import gate
    acks = []
    monkeypatch.setattr(gate, 'ack_gateway_approval', lambda route, request_id: acks.append((route, request_id)))
    return acks


class _Channel:
    """Collects the frames a worker would write to its control pipe."""

    def __init__(self):
        self.frames = []
        self.lock = threading.Lock()

    def send(self, kind, **payload):
        with self.lock:
            self.frames.append({'type': kind, **payload})


def _controls():
    # An already-finished control stream: the reader thread exits without touching stdin.
    channel = _Channel()
    controls = WorkerControls(channel, 'route', stream=io.BytesIO(b'{"type": "finish"}\n'))
    assert controls.finish.wait(5)
    return controls, channel


def _accept(owner, frame):
    return _prompt_frame(owner.authority, REF, {'generation': owner.generation},
                         SimpleNamespace(respond=lambda *_a: None), frame)


# -- the worker's frames are exactly the contract, and the owner accepts them -------------------------

def test_the_worker_approval_frame_is_the_contract_the_owner_accepts(owner, acked):
    controls, channel = _controls()
    controls.approval(dict(APPROVAL_DATA))
    assert acked == [('route', 'w-approval-1')]
    [frame] = channel.frames
    assert set(frame) == APPROVAL_FRAME_FIELDS
    assert set(frame['data']) == APPROVAL_DATA_FIELDS
    assert _accept(owner, frame) is True
    assert 'w-approval-1' in owner.live.controls.remote_responders


def test_the_worker_clarify_frame_is_the_contract_the_owner_accepts(owner, monkeypatch):
    from approval import clarify_gateway
    monkeypatch.setattr(clarify_gateway, 'get_clarify_timeout', lambda: 0.05)
    controls, channel = _controls()
    assert controls._ask('Go?', ['yes', 'no'], False) is None  # nothing answers it here: only the shape matters
    assert [frame['type'] for frame in channel.frames] == [CLARIFY, 'prompt_settled']
    frame = channel.frames[0]
    assert set(frame) == CLARIFY_FRAME_FIELDS
    assert _accept(owner, frame) is True


def test_approval_payload_drops_keys_outside_the_contract():
    assert 'pattern_key' not in approval_payload({**APPROVAL_DATA, 'pattern_key': SECRET})


def test_the_owner_still_accepts_a_partial_approval_data_object(owner):
    """The contract limits extras, not omissions: the gate may send just a request id."""
    assert _accept(owner, {'type': APPROVAL, 'data': {'request_id': 'partial-1', 'command': 'ls'}}) is True


# -- a mismatch is refused with the key/type difference and no value ----------------------------------

def _approval_frame(**overrides):
    frame = {'type': APPROVAL, 'data': dict(APPROVAL_DATA)}
    frame.update(overrides)
    return frame


def _clarify_frame(**overrides):
    frame = {'type': CLARIFY, 'prompt_id': 'w-clarify-1', 'question': 'Go?',
             'choices': ['yes', 'no'], 'multi_select': False}
    frame.update(overrides)
    return frame


def _refusal(owner, frame):
    with pytest.raises(AuthorityRefusal) as caught:
        _accept(owner, frame)
    assert caught.value.reason == 'invalid_worker_frame'
    return caught.value


@pytest.mark.parametrize('frame, expected', [
    (_approval_frame(note=SECRET), 'unexpected keys: note'),
    (_approval_frame(data={**APPROVAL_DATA, 'pattern_key': SECRET}), 'data unexpected keys: pattern_key'),
    ({'type': APPROVAL}, 'missing keys: data'),
    (_clarify_frame(multi_select=None), 'multi_select is not a bool (got NoneType)'),
    ({k: v for k, v in _clarify_frame().items() if k != 'choices'}, 'missing keys: choices'),
    (_clarify_frame(extra=SECRET), 'unexpected keys: extra'),
    (_clarify_frame(question=42), 'question is not a str (got int)'),
    (_clarify_frame(choices=['yes', [SECRET]]), 'choices[1] is not a str (got list)'),
])
def test_a_shape_mismatch_names_the_key_or_type_and_leaks_no_value(owner, frame, expected):
    refusal = _refusal(owner, frame)
    detail = refusal.detail or ''
    assert expected in detail
    assert SECRET not in detail and SECRET not in str(refusal)
    # Nothing was registered for a frame the owner refused.
    assert owner.live.controls.remote_responders == {}


def test_a_pending_prompt_id_is_refused_without_echoing_it(owner):
    assert _accept(owner, _clarify_frame()) is True
    refusal = _refusal(owner, _clarify_frame())
    assert (refusal.field, refusal.detail) == ('prompt_id', 'missing, empty or already pending')
    assert 'w-clarify-1' not in str(refusal)
