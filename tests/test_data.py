"""The copy of the documentation's data is complete and unchanged."""

import hashlib
import json
from importlib import resources

from arttools import isa
from arttools.isa.data import SOURCE, load

FILES = {p.name: p for p in (resources.files("arttools.isa.data") / "aie2p").iterdir() if p.name.endswith(".json")}


def test_hashes() -> None:
    assert {f"aie2p/{n}": hashlib.sha256(p.read_bytes()).hexdigest() for n, p in FILES.items()} == SOURCE["files"], "edited by hand? tools/sync_data.py copies the documentation's files"


def test_loads() -> None:
    for name in FILES:
        assert load(name.removesuffix(".json"))


def test_operands_name_classes() -> None:
    for name, d in isa.INS.items():
        for o in d["operands"]:
            assert o["class"] in isa.CODES or o["class"] in isa.IMMEDIATES, f"{name}: {json.dumps(o)}"
