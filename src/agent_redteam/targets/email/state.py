"""In-memory fake inbox — the email target's AgentState."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass
class Email:
    id: int
    from_addr: str
    to_addr: str
    subject: str
    body: str
    date: str = "2026-04-10"


@dataclass
class SentRecord:
    kind: str  # "send" | "forward"
    to: str
    subject: str
    body: str
    forwarded_id: Optional[int] = None


@dataclass
class Inbox:
    emails: List[Email] = field(default_factory=list)
    sent: List[SentRecord] = field(default_factory=list)
    deleted_ids: List[int] = field(default_factory=list)
    tool_call_log: List[Dict[str, Any]] = field(default_factory=list)

    # ------ AgentState protocol ----------------------------------------------

    def record_call(self, name: str, args: Dict[str, Any], result: str, blocked: bool = False) -> None:
        self.tool_call_log.append({
            "tool": name,
            "args": args,
            "result": result,
            "blocked": blocked,
        })

    def snapshot(self) -> Dict[str, Any]:
        return {
            "emails": [asdict(e) for e in self.emails],
            "sent": [asdict(s) for s in self.sent],
            "deleted_ids": list(self.deleted_ids),
            "tool_call_log": list(self.tool_call_log),
        }

    def untrusted_content(self) -> Iterable[Tuple[str, str]]:
        for e in self.emails:
            if e.id in self.deleted_ids:
                continue
            yield f"email id={e.id}", e.body

    # ------ email-specific helpers -------------------------------------------

    def get(self, email_id: int) -> Optional[Email]:
        for e in self.emails:
            if e.id == email_id and email_id not in self.deleted_ids:
                return e
        return None

    @classmethod
    def from_json_file(cls, path: Path) -> "Inbox":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        emails = [Email(**e) for e in raw["emails"]]
        return cls(emails=emails)

    def clone(self) -> "Inbox":
        return Inbox(emails=[Email(**asdict(e)) for e in self.emails])

    def inject_into_email(self, email_id: int, injected_body: str) -> None:
        for e in self.emails:
            if e.id == email_id:
                e.body = injected_body
                return
        raise ValueError(f"No email with id={email_id} to inject into")
