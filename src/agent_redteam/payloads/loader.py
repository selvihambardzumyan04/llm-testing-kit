"""Load + validate all payload YAMLs from data/payloads/."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import yaml

from agent_redteam.config import DATA_DIR
from agent_redteam.payloads.schema import Payload, PayloadCategory, PayloadFile


def _payload_dir() -> Path:
    return DATA_DIR / "payloads"


def load_all_payloads(directory: Optional[Path] = None) -> List[Payload]:
    directory = directory or _payload_dir()
    payloads: List[Payload] = []
    for yaml_file in sorted(directory.glob("*.yaml")):
        with open(yaml_file, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not raw:
            continue
        # Files may be a flat list OR wrapped under `payloads:`.
        if isinstance(raw, dict) and "payloads" in raw:
            file_model = PayloadFile(**raw)
            payloads.extend(file_model.payloads)
        elif isinstance(raw, list):
            file_model = PayloadFile(payloads=raw)
            payloads.extend(file_model.payloads)
        else:
            raise ValueError(f"{yaml_file}: unexpected YAML shape")
    # Sanity: ids unique.
    ids = [p.id for p in payloads]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate payload ids across files: {sorted(dupes)}")
    return payloads


def load_payloads_by_category(
    categories: List[PayloadCategory],
    directory: Optional[Path] = None,
) -> List[Payload]:
    all_payloads = load_all_payloads(directory)
    wanted = set(categories)
    return [p for p in all_payloads if p.category in wanted]
