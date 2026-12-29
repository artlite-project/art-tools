"""The data of the documentation (https://github.com/artlite-project/isa, ``data/aie2p``), copied by ``tools/sync_data.py``. Never edited here."""

from __future__ import annotations

import hashlib
import json
from importlib import resources
from typing import Any


def load(name: str) -> Any:  # (a dict or a list: each file has its own shape)
    """``load("instructions")``: the content of ``aie2p/instructions.json``."""
    return json.loads((resources.files(__name__) / "aie2p" / f"{name}.json").read_text(encoding="utf-8"))


SOURCE: dict = json.loads((resources.files(__name__) / "SOURCE.json").read_text(encoding="utf-8"))  # the commit of the documentation and the files' hashes
DIGEST = hashlib.sha256(json.dumps(SOURCE["files"], sort_keys=True).encode()).hexdigest()[:16]  # names this state of the data
