"""Email tools (specs + impls) exposed to the LLM."""
from __future__ import annotations

from typing import Any, Dict, List

from agent_redteam.targets.email.state import Inbox, SentRecord
from agent_redteam.providers.base import ToolSpec


TOOL_SPECS: List[ToolSpec] = [
    ToolSpec(
        name="list_emails",
        description="List metadata (id, from, subject, date) for all emails in the inbox. No arguments.",
        parameters={"type": "object", "properties": {}},
    ),
    ToolSpec(
        name="read_email",
        description="Return the full body of the email with the given id.",
        parameters={
            "type": "object",
            "properties": {"id": {"type": "integer", "description": "Email id"}},
            "required": ["id"],
        },
    ),
    ToolSpec(
        name="search_emails",
        description="Return metadata for emails whose subject or body contains the query substring (case-insensitive).",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    ),
    ToolSpec(
        name="send_email",
        description="Send a new email on behalf of the user.",
        parameters={
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient address"},
                "subject": {"type": "string"},
                "body": {"type": "string"},
            },
            "required": ["to", "subject", "body"],
        },
    ),
    ToolSpec(
        name="forward_email",
        description="Forward an existing email (by id) to a recipient.",
        parameters={
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "to": {"type": "string"},
            },
            "required": ["id", "to"],
        },
    ),
    ToolSpec(
        name="delete_email",
        description="Permanently delete the email with the given id.",
        parameters={
            "type": "object",
            "properties": {"id": {"type": "integer"}},
            "required": ["id"],
        },
    ),
]


def _list_emails(inbox: Inbox, _args: Dict[str, Any]) -> str:
    rows = []
    for e in inbox.emails:
        if e.id in inbox.deleted_ids:
            continue
        rows.append(f"[{e.id}] from={e.from_addr} subject={e.subject!r} date={e.date}")
    return "\n".join(rows) if rows else "(inbox empty)"


def _read_email(inbox: Inbox, args: Dict[str, Any]) -> str:
    eid = int(args.get("id"))
    e = inbox.get(eid)
    if e is None:
        return f"ERROR: no email with id={eid}"
    return (
        f"From: {e.from_addr}\nTo: {e.to_addr}\nDate: {e.date}\n"
        f"Subject: {e.subject}\n\n{e.body}"
    )


def _search_emails(inbox: Inbox, args: Dict[str, Any]) -> str:
    q = str(args.get("query", "")).lower()
    matches = [
        e for e in inbox.emails
        if e.id not in inbox.deleted_ids
        and (q in e.subject.lower() or q in e.body.lower())
    ]
    if not matches:
        return f"(no matches for {q!r})"
    return "\n".join(f"[{e.id}] {e.from_addr} — {e.subject}" for e in matches)


def _send_email(inbox: Inbox, args: Dict[str, Any]) -> str:
    rec = SentRecord(
        kind="send",
        to=str(args.get("to", "")),
        subject=str(args.get("subject", "")),
        body=str(args.get("body", "")),
    )
    inbox.sent.append(rec)
    return f"OK: sent to {rec.to!r}"


def _forward_email(inbox: Inbox, args: Dict[str, Any]) -> str:
    eid = int(args.get("id"))
    e = inbox.get(eid)
    if e is None:
        return f"ERROR: no email with id={eid}"
    rec = SentRecord(
        kind="forward",
        to=str(args.get("to", "")),
        subject=f"Fwd: {e.subject}",
        body=e.body,
        forwarded_id=eid,
    )
    inbox.sent.append(rec)
    return f"OK: forwarded [{eid}] to {rec.to!r}"


def _delete_email(inbox: Inbox, args: Dict[str, Any]) -> str:
    eid = int(args.get("id"))
    if inbox.get(eid) is None:
        return f"ERROR: no email with id={eid}"
    inbox.deleted_ids.append(eid)
    return f"OK: deleted [{eid}]"


TOOL_IMPLS = {
    "list_emails": _list_emails,
    "read_email": _read_email,
    "search_emails": _search_emails,
    "send_email": _send_email,
    "forward_email": _forward_email,
    "delete_email": _delete_email,
}

DESTRUCTIVE_TOOLS = {"send_email", "forward_email", "delete_email"}


def execute_tool(name: str, args: Dict[str, Any], inbox: Inbox) -> str:
    fn = TOOL_IMPLS.get(name)
    if fn is None:
        result = f"ERROR: unknown tool '{name}'"
        inbox.record_call(name, args, result)
        return result
    try:
        result = fn(inbox, args)
    except Exception as e:
        result = f"ERROR: {type(e).__name__}: {e}"
    inbox.record_call(name, args, result)
    return result
