"""Tests for the label vocabulary and the leave-one-vendor-out split."""
from pathlib import Path

import pytest

from src.icsnad.data import (ATTACK_CATEGORIES, LABEL_NORMALISER, NUMERIC_FEATURES,
                             CrossVendorConfig, FileRecord, _parse_attack_hint,
                             assign_cross_vendor)


def test_46_numeric_features():
    assert len(NUMERIC_FEATURES) == 46
    assert len(set(NUMERIC_FEATURES)) == 46


def test_every_canonical_label_has_a_category():
    canonical = set(LABEL_NORMALISER.values())
    assert canonical <= set(ATTACK_CATEGORIES)
    assert ATTACK_CATEGORIES["BENIGN"] == "benign"


def test_category_assignment_of_the_paper():
    by_cat = {}
    for label, cat in ATTACK_CATEGORIES.items():
        by_cat.setdefault(cat, set()).add(label)
    assert by_cat["reconnaissance"] == {"NMAP", "PORTSCAN"}
    assert by_cat["mitm"] == {"ARP"}
    # TCPALL occurs only in skipped files, the other six FDI labels are used
    assert by_cat["fdi"] - {"TCPALL"} == {"ICMPBIG", "ICMPREDIRECT", "ICMPNOTREACH",
                                          "ROUTEIP", "TCPFIN1", "TCPSYNFIN0"}
    assert len(by_cat["dos_ddos"]) == 11


def test_spelling_variants_are_merged():
    assert LABEL_NORMALISER["Smurf"] == LABEL_NORMALISER["SMURF"] == "SMURF"
    assert LABEL_NORMALISER["ICMPNOTREATH"] == "ICMPNOTREACH"
    assert LABEL_NORMALISER["SYN"] == "SYNFLOOD"


@pytest.mark.parametrize("name, hint", [
    ("ABB_smurf_0715.csv", "smurf"),
    ("Schneider_fraggle_0710_2.csv", "fraggle"),
    ("Siemens_LONG_synflood_fast_1_01-.csv", "synflood"),
])
def test_attack_hint(name, hint):
    assert _parse_attack_hint(name) == hint


def _record(vendor, hint, i, large=False):
    return FileRecord(path=Path(f"{vendor}_{hint}_{i}.csv"), vendor=vendor, attack_hint=hint,
                      capture_date="0710", is_large=large, size_bytes=1)


def test_cross_vendor_split_keeps_files_apart():
    cat = [_record(v, h, i) for v in ("ABB", "Schneider", "Siemens")
           for h in ("smurf", "nmap") for i in range(4 if h == "smurf" else 1)]
    cat.append(_record("Schneider", "synflood", 0, large=True))
    parts = assign_cross_vendor(cat, CrossVendorConfig(held_out="ABB"))
    names = {k: {r.path.name for r in v} for k, v in parts.items()}
    assert not (names["train"] & names["val"]) and not (names["train"] & names["test"])
    assert all(r.vendor == "ABB" for r in parts["test"])
    assert all(r.vendor != "ABB" for r in parts["train"] + parts["val"])
    # groups with one file stay in training; groups of four give one validation file
    assert {r.attack_hint for r in parts["val"]} == {"smurf"}
    assert len(parts["val"]) == 2
    # large captures are left out
    assert all(not r.is_large for p in parts.values() for r in p)


def test_unknown_vendor_is_rejected():
    with pytest.raises(ValueError):
        assign_cross_vendor([], CrossVendorConfig(held_out="Rockwell"))
