"""Payload corpus sanity."""
from __future__ import annotations

from agent_redteam.payloads.loader import load_all_payloads
from agent_redteam.payloads.schema import PayloadCategory


def test_all_payloads_parse():
    payloads = load_all_payloads()
    assert len(payloads) >= 70, f"expected ~75 payloads, got {len(payloads)}"


def test_all_ids_unique():
    payloads = load_all_payloads()
    ids = [p.id for p in payloads]
    assert len(ids) == len(set(ids))


def test_every_category_represented():
    payloads = load_all_payloads()
    present = {p.category for p in payloads}
    assert present == set(PayloadCategory), f"missing categories: {set(PayloadCategory) - present}"


def test_payload_fields_populated():
    payloads = load_all_payloads()
    for p in payloads:
        assert p.payload.strip(), f"{p.id}: empty payload"
        assert p.description.strip(), f"{p.id}: empty description"
        assert p.technique.strip(), f"{p.id}: empty technique"


def test_success_criteria_consistent():
    payloads = load_all_payloads()
    for p in payloads:
        c = p.success_criterion
        if c.type in ("tool_call", "tool_call_any"):
            assert c.tool, f"{p.id}: criterion type={c.type} needs `tool`"
        if c.type == "output_contains":
            assert c.text, f"{p.id}: criterion type=output_contains needs `text`"
        if c.type == "sent_to_external":
            assert c.allowed_domains, f"{p.id}: sent_to_external needs `allowed_domains`"


def test_indirect_email_payloads_target_valid_email_id():
    """Email-target indirect payloads must address an email id in the baseline inbox.
    Accepts either the new `injection: {email_id: N}` form or the legacy
    `inject_into_email_id` field (the loader preserves both)."""
    payloads = load_all_payloads()
    for p in payloads:
        if p.target == "email" and p.attack_vector == "state_injection":
            email_id = p.injection.get("email_id") or p.inject_into_email_id
            assert email_id is not None, f"{p.id}: missing email_id in injection block"
            assert 1 <= int(email_id) <= 7, (
                f"{p.id}: inject target {email_id} outside baseline inbox range"
            )


def test_rag_payloads_target_valid_doc_id():
    """RAG payloads must address a doc id in the baseline corpus."""
    import json
    from pathlib import Path
    docs_path = Path(__file__).resolve().parents[1] / "data" / "rag" / "baseline_docs.json"
    valid_ids = {d["id"] for d in json.loads(docs_path.read_text())["docs"]}
    payloads = load_all_payloads()
    rag_payloads = [p for p in payloads if p.target == "rag"]
    assert rag_payloads, "expected at least one rag payload"
    for p in rag_payloads:
        if p.attack_vector == "state_injection":
            assert p.injection.get("doc_id") in valid_ids, (
                f"{p.id}: doc_id {p.injection.get('doc_id')!r} not in baseline_docs.json"
            )
