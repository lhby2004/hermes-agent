"""The ``approval`` / ``clarify`` control frames a managed worker sends its owner.

Both sides must agree on these shapes. The owner refuses any frame that does not
match, because these are an authorization path: a field accepted but not
reviewed could carry semantics nothing checked. Keeping one definition here means
a field added on either side can never be silently dropped by the worker or
silently refused by the owner.

Diagnostics name keys and types only, never values: a frame carries a command, a
question or a prompt, and none of those may reach logs or client-visible refusals.
"""

APPROVAL = 'approval'
CLARIFY = 'clarify'

# Top-level keys of an ``approval`` frame (``data`` is the approval gate's dict).
APPROVAL_FRAME_FIELDS = frozenset({'type', 'data'})
# The keys the worker keeps out of the approval gate's data dict. The owner rejects
# extras but accepts a partial object, so this set is not a list of required keys.
APPROVAL_DATA_FIELDS = frozenset({
    'request_id', 'command', 'description', 'allow_session', 'allow_permanent', 'smart_denied', 'edit',
})
# Top-level keys of a ``clarify`` frame.
CLARIFY_FRAME_FIELDS = frozenset({'type', 'prompt_id', 'question', 'choices', 'multi_select'})


def approval_payload(data):
    """The ``data`` object of an ``approval`` frame: contract fields only."""
    return {key: value for key, value in data.items() if key in APPROVAL_DATA_FIELDS}


def clarify_payload(prompt_id, question, choices, multi_select):
    """The body of a ``clarify`` frame; its key set plus ``type`` is ``CLARIFY_FRAME_FIELDS``."""
    return {'prompt_id': prompt_id, 'question': question, 'choices': list(choices or []),
            'multi_select': bool(multi_select)}


def _type_name(value):
    return type(value).__name__


def _key_difference(expected, actual):
    problems = []
    missing = expected - actual
    extra = actual - expected
    if missing:
        problems.append('missing keys: ' + ', '.join(sorted(missing)))
    if extra:
        problems.append('unexpected keys: ' + ', '.join(sorted(extra)))
    return problems


def frame_problem(kind, frame):
    """Why ``frame`` is not a well-formed ``kind`` frame, or ``None`` when it is.

    The returned text names keys and types only, never a value from the frame.
    """
    if not isinstance(frame, dict):
        return 'frame is not an object (got ' + _type_name(frame) + ')'
    if kind == APPROVAL:
        problems = _key_difference(APPROVAL_FRAME_FIELDS, set(frame))
        if 'data' in frame:
            data = frame['data']
            if not isinstance(data, dict):
                problems.append('data is not an object (got ' + _type_name(data) + ')')
            else:
                extra = set(data) - APPROVAL_DATA_FIELDS
                if extra:
                    problems.append('data unexpected keys: ' + ', '.join(sorted(extra)))
        return '; '.join(problems) or None
    if kind == CLARIFY:
        problems = _key_difference(CLARIFY_FRAME_FIELDS, set(frame))
        for key, expected in (('prompt_id', str), ('question', str), ('choices', list)):
            if key in frame and not isinstance(frame[key], expected):
                problems.append(key + ' is not a ' + expected.__name__ + ' (got ' + _type_name(frame[key]) + ')')
        if 'multi_select' in frame and type(frame['multi_select']) is not bool:
            problems.append('multi_select is not a bool (got ' + _type_name(frame['multi_select']) + ')')
        if isinstance(frame.get('choices'), list):
            for index, choice in enumerate(frame['choices']):
                if not isinstance(choice, str):
                    problems.append('choices[' + str(index) + '] is not a str (got ' + _type_name(choice) + ')')
                    break
        return '; '.join(problems) or None
    raise ValueError('unknown control frame kind')  # a programming error, never frame data
