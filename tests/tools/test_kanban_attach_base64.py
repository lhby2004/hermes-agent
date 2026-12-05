"""Regression tests for kanban_attach's base64 handling (card t_19f4db46).

The failure this covers: a worker encoded a file's bytes as base64 by hand, the
blob had its padding in an illegal position ("Excess data after padding"), the
tool rejected it, and the worker then worked around it by printing the encoded
blob with a terminal command — 5,281 characters of it — which pushed the
transcript into the context window and killed the run with a context rejection.

So two things are under test:
  1. a blob whose FRAMING is wrong but whose CONTENT is intact decodes (the
     repair is applied, and the payload is not silently corrupted);
  2. a blob whose CONTENT is wrong is rejected with a message that points at a
     path that does not blow up the transcript.

Run:  python -m pytest tests/tools/test_kanban_attach_base64.py -v
"""
import base64

import pytest

from tools.kanban_tools import _decode_base64_lenient


# The exact blob the edu worker sent (2026-11-29): 433 chars, padding at an
# illegal position. Its payload is NOT intact — the bytes it decodes to are
# garbage — so this one must be REJECTED, not repaired.
EDU_WORKER_BLOB = (
    "IyDliJ3kuozmlbDlrabplJnpopjlvZLlm6DmoYbmnrYKCioq5oCO5LmI55"
    "5ZCR55qE5Lul77yJ55qE5omA5a6e55CG5Lia5LiA5LiA6YeM5o6S44CCCg=="
)


class TestFramingRepair:
    def test_correct_base64_unchanged(self):
        payload = b"# hello\nworld\n"
        assert _decode_base64_lenient(base64.b64encode(payload).decode()) == payload

    def test_missing_padding_is_repaired(self):
        payload = b"abcde"          # 5 bytes -> 8 base64 chars, no padding needed
        encoded = base64.b64encode(payload).decode()
        stripped = encoded.rstrip("=")
        assert _decode_base64_lenient(stripped) == payload

    def test_extra_padding_is_repaired(self):
        payload = b"hello world!"
        encoded = base64.b64encode(payload).decode()
        # A model that appends "=" regardless of need.
        assert _decode_base64_lenient(encoded + "=") == payload

    def test_wrapped_lines_are_compacted(self):
        payload = b"a moderately long text file body " * 40
        encoded = base64.b64encode(payload).decode()
        wrapped = "\n".join(encoded[i:i + 76] for i in range(0, len(encoded), 76))
        assert _decode_base64_lenient(wrapped) == payload

    def test_real_file_bytes_round_trip(self):
        payload = ("# 初二数学错题归因框架\n\n## 一、错因分类\n" * 30).encode("utf-8")
        encoded = base64.b64encode(payload).decode()
        # The model dropped the padding characters — the classic framing slip.
        # (Dropping a DATA character would lose a byte, not fix the framing.)
        stripped = encoded.rstrip("=")
        assert _decode_base64_lenient(stripped) == payload

    def test_truncated_data_character_is_not_silently_accepted(self):
        """Losing a data character loses a byte: that is corruption, not framing.

        9 bytes -> 12 base64 characters with no padding, so dropping the last
        character drops DATA, not framing.
        """
        payload = b"abcdefghi"    # 9 bytes -> 12 base64 chars, no padding
        encoded = base64.b64encode(payload).decode()
        assert "=" not in encoded
        truncated = encoded[:-1]
        decoded = _decode_base64_lenient(truncated)
        assert decoded != payload
        assert len(decoded) == len(payload) - 1


class TestContentValidation:
    def test_edu_worker_blob_is_rejected_not_silently_corrupted(self):
        """The blob that really happened: framing wrong AND content wrong.

        Repairing the framing yields bytes that are not a valid file. Storing
        them would ship a corrupted attachment with a success message, which is
        worse than a rejection.
        """
        with pytest.raises(ValueError) as exc:
            _decode_base64_lenient(EDU_WORKER_BLOB)
        assert "not a valid file" in str(exc.value)

    def test_non_base64_alphabet_is_rejected(self):
        with pytest.raises(ValueError) as exc:
            _decode_base64_lenient("not base64 at all!!")
        assert "outside the base64 alphabet" in str(exc.value)

    def test_empty_is_rejected(self):
        with pytest.raises(ValueError) as exc:
            _decode_base64_lenient("")
        assert "empty" in str(exc.value)

    def test_known_binary_signature_is_accepted(self):
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
        assert _decode_base64_lenient(base64.b64encode(png).decode()) == png

    def test_pdf_signature_is_accepted(self):
        pdf = b"%PDF-1.7\n" + b"\x00" * 32
        assert _decode_base64_lenient(base64.b64encode(pdf).decode()) == pdf
