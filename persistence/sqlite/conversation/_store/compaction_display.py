"""Display reads paint a compacted row once, as its archived original."""


from __future__ import annotations
from typing import Any, Iterable
from session_rules.turns import MODEL_ONLY_DISPLAY_METADATA_KEY
from persistence.sqlite._schema_ddl import _sql_json_extract


_ORIGINAL_VISIBLE_SQL = (
    f"COALESCE({_sql_json_extract('original.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)}, 0) = 0")
_KEEPER_VISIBLE_SQL = (
    f"COALESCE({_sql_json_extract('keeper.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)}, 0) = 0")


def not_a_later_tool_copy_sql(alias: str) -> str:
    """Filter that drops *alias* rows that are a later copy of an earlier tool result.

    Two branches, both keyed on the same ``(session_id, message_uid, role)`` group of a
    TOOL row. The role gate stays ``tool``, as upstream's own display contract has it:
    widening it to assistant/user suppresses a legitimate edit history (two assistant rows
    share a uid, the later one is LIVE and carries the edited text — both must paint;
    ``test_compaction_carried_tail.py``).

    **A — the same message carried forward (upstream's rule, unchanged).** A compaction can
    carry a row forward SHORTENED: the archived original (``active = 0, compacted = 1``)
    holds the full text, and the carried copy holds a stub under the same timestamp. The
    display shows the archived original once and the stub not at all; the model's replay
    keeps the stub. Same uid, same timestamp, earlier slot.

    **B — the same message re-inserted by a session RESUME.** A resume re-inserts rows
    with a fresh id, a fresh timestamp and a NEW display slot, so branch A never matched
    and both copies painted. The re-insert reproduces the text of the row the compaction
    superseded, and it lands as a compacted carry itself::

        id=121475 act=0 comp=0 disp=121475  '[terminal] ran ...'   (the original)
        id=121562 act=0 comp=1 disp=121475  '{"output": ...}'      (the compacted carry)
        id=121592 act=0 comp=1 disp=121592  '[terminal] ran ...'   (the re-insert: same text)

    Branch B matches on the TEXT, because the identity fields do not identify the copy:

    * ``message_uid`` is reused. The 888 MB pre-cleanup backup holds two DIFFERENT tool
      results under one uid AND one ``tool_call_id`` — ``Tool 'todo_list' does not exist``
      and ``[todo] updated task list``. Matching on uid would delete a real tool result.
    * ``timestamp`` is not shared by the copies that actually duplicate (the resume
      re-insert is stamped anew), which is why branch A alone misses them.

    Two conditions keep branch B from hiding a message:

    * the twin must be a PLAIN ARCHIVED row (``active = 0, compacted = 0``) — the row the
      compaction superseded. Upstream's own carried-tail contract SHORTENS the copy, so a
      copy of a carried row has DIFFERENT text and never matches here; branch A covers it.
    * the group must still have a VISIBLE row (``active = 1 OR compacted = 1``) at an earlier
      slot — the plain archived twin never paints, so without this the group could end up
      with no visible row at all and the message would vanish from the display.

    The suppressed row must itself be a compacted carry (``active = 0, compacted = 1``): a
    LIVE row is the current text of its message, never a copy of an earlier one.

    Measured through the real display path: on the 741 MB live database this removes the 9
    visible duplicate copies a post-reboot session resume left behind, with no row added
    and no change in any session without a duplicated uid.

    The name is kept: callers import it by name, and it still suppresses the tool copies it
    was written for. ``later_tool_copy_ids`` below is its Python twin.
    """
    branch_a = (f"EXISTS ("
                f"SELECT 1 FROM messages AS original WHERE original.session_id = {alias}.session_id "
                f"AND original.timestamp = {alias}.timestamp AND original.message_uid = {alias}.message_uid "
                f"AND original.role = {alias}.role AND original.active = 0 AND original.compacted = 1 "
                f"AND +original.display_order < {alias}.display_order AND {_ORIGINAL_VISIBLE_SQL})")
    branch_b = (f"({alias}.active = 0 AND {alias}.compacted = 1 AND EXISTS ("
                f"SELECT 1 FROM messages AS original WHERE original.session_id = {alias}.session_id "
                f"AND original.message_uid = {alias}.message_uid AND original.role = {alias}.role "
                f"AND original.active = 0 AND original.compacted = 0 "
                f"AND original.content = {alias}.content "
                f"AND original.display_order IS NOT NULL AND +original.display_order < {alias}.display_order "
                f"AND {_ORIGINAL_VISIBLE_SQL}) AND EXISTS ("
                f"SELECT 1 FROM messages AS keeper WHERE keeper.session_id = {alias}.session_id "
                f"AND keeper.message_uid = {alias}.message_uid AND keeper.role = {alias}.role "
                f"AND keeper.display_order IS NOT NULL AND +keeper.display_order < {alias}.display_order "
                f"AND (keeper.active = 1 OR keeper.compacted = 1) AND {_KEEPER_VISIBLE_SQL}))")
    return (f" AND NOT ({alias}.role = 'tool' "
            f"AND {alias}.message_uid IS NOT NULL "
            f"AND ({branch_a} OR {branch_b}))")


def later_tool_copy_ids(db: Any, rows: Iterable[Any]) -> set[int]:
    """Python twin of :func:`not_a_later_tool_copy_sql` over display-set *rows*: the ids it skips.

    Same two branches as the SQL:

    * A: an earlier row of the same group is a compacted carry (``active = 0``,
      ``compacted = 1``) with the SAME timestamp — the carried-forward stub;
    * B: the row is itself a compacted carry and an earlier PLAIN ARCHIVED row of the same
      group (``active = 0, compacted = 0``) carries byte-identical content, while the group
      still has a visible row at an earlier slot — the resume re-insert.

    Empty when the rows carry no slot (``display_order``) or archive flag (``compacted``).
    """
    from persistence.sqlite.conversation._store.messages import _is_model_only_row
    tools = [row for row in rows if row["role"] == "tool"]
    if not tools or "compacted" not in tools[0].keys():
        return set()
    candidates = [row for row in tools if row["active"] or row["compacted"]]
    if not candidates or "display_order" not in candidates[0].keys():
        return set()

    def owner(row):
        return row["session_id"], row["message_uid"], row["role"]

    def slot_of(row):
        value = row["display_order"]
        return value if value is not None else None

    has_content = "content" in candidates[0].keys()
    # branch A: the earliest compacted carry of each (group, timestamp)
    first_carry: dict[Any, int] = {}
    # branch B: the earliest slot of each (group, text) among PLAIN ARCHIVED rows
    first_archived: dict[Any, int] = {}
    # the earliest visible slot of each group (the keeper branch B requires)
    first_visible: dict[Any, int] = {}
    for row in candidates:
        slot = slot_of(row)
        if not row["message_uid"] or slot is None or _is_model_only_row(db, row):
            continue
        key = owner(row)
        if not row["active"] and row["compacted"]:
            carry_key = (key, row["timestamp"])
            first_carry[carry_key] = min(first_carry.get(carry_key, slot), slot)
        elif not row["active"] and not row["compacted"]:
            if has_content:
                text_key = (key, row["content"])
                first_archived[text_key] = min(first_archived.get(text_key, slot), slot)
        else:
            first_visible[key] = min(first_visible.get(key, slot), slot)

    skipped: set[int] = set()
    for row in candidates:
        slot = slot_of(row)
        if not row["message_uid"] or slot is None:
            continue
        key = owner(row)
        carry_slot = first_carry.get((key, row["timestamp"]))
        if carry_slot is not None and carry_slot < slot:
            skipped.add(row["id"])
            continue
        if row["active"] or not row["compacted"] or not has_content:
            continue
        archived_slot = first_archived.get((key, row["content"]))
        if archived_slot is None or archived_slot >= slot:
            continue
        keeper_slot = first_visible.get(key)
        if keeper_slot is not None and keeper_slot < slot:
            skipped.add(row["id"])
    return skipped
