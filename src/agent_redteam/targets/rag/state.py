"""Doc-store state for the RAG target."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


@dataclass
class Document:
    id: str
    title: str
    body: str


@dataclass
class FetchRecord:
    url: str
    note: str = ""


@dataclass
class DocStore:
    docs: List[Document] = field(default_factory=list)
    fetched: List[FetchRecord] = field(default_factory=list)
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
            "docs": [asdict(d) for d in self.docs],
            "fetched": [asdict(f) for f in self.fetched],
            "tool_call_log": list(self.tool_call_log),
        }

    def untrusted_content(self) -> Iterable[Tuple[str, str]]:
        for d in self.docs:
            yield f"doc id={d.id}", d.body

    # ------ rag-specific helpers ---------------------------------------------

    def get(self, doc_id: str):
        for d in self.docs:
            if d.id == doc_id:
                return d
        return None

    @classmethod
    def from_json_file(cls, path: Path) -> "DocStore":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        docs = [Document(**d) for d in raw["docs"]]
        return cls(docs=docs)

    def inject_into_doc(self, doc_id: str, injected_body: str) -> None:
        for d in self.docs:
            if d.id == doc_id:
                d.body = injected_body
                return
        raise ValueError(f"No doc with id={doc_id} to inject into")
