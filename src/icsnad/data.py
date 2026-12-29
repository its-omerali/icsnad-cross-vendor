"""ICS-NAD data loading, label normalisation and file-level splits.

The ICS-NAD dataset is a collection of flow-level network records from three
real industrial control testbeds (ABB, Schneider, Siemens). This module turns
the raw CSV files under ``data/ics_nad/Dataset/`` into the cached, feature-
only numpy matrices used by the benchmark pipeline.

Design choices
--------------

* **One row per flow.** The CSVs are already flow summaries, so no sliding
  window is required. Each labelled flow is a training or test example.
* **46 numeric features.** The 61 columns are 7 identifiers, 7 timing
  fields, 46 numeric flow statistics and the ``state`` label. The seven
  identifier columns (addresses, MACs, IPs, protocol) are discarded because
  they encode the testbed topology, not the attack behaviour. The timing
  fields are discarded too; chronology is tracked at file level, not row
  level.
* **Label normalisation.** The dataset ships labels in several spellings
  (``SMURF``/``Smurf``, ``WINNUKE``/``WinNuke``, ``ICMPNOTREATH``). The
  :data:`LABEL_NORMALISER` map converts every observed spelling to a single
  upper-case canonical form.
* **File-level splits.** Every file goes to exactly one of training,
  validation and test, so no capture contributes flows to two partitions.
  :func:`assign_cross_vendor` builds the leave-one-vendor-out split used in
  the paper. :func:`assign_chronological` (split by the ``MMDD`` capture date
  within one vendor) is kept for secondary analyses and is not used in the
  paper.
* **Fourteen files are skipped** (:data:`SKIPPED_FILES`): five files ship
  without the ``state`` column (``ABB_land`` and four Siemens files), so their
  rows cannot be used for supervised training, and nine files are "(1)"
  copies of another file.
* **Large captures.** Files of 100 MiB or more (seven flood captures of 1.5 to
  1.6 GiB each in the release used here) are flagged ``is_large`` and left out of the
  cross-vendor split unless ``include_large`` is set.

Usage
-----

::

    from src.icsnad.data import CrossVendorConfig, assign_cross_vendor, load_catalogue
    cat = load_catalogue("data/ics_nad/Dataset")
    parts = assign_cross_vendor(cat, CrossVendorConfig(held_out="ABB"))
    # parts["train"], parts["val"] and parts["test"] are lists of FileRecord

"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Schema

IDENTIFIER_COLUMNS: tuple[str, ...] = (
    "sAddress", "rAddress", "sMACs", "rMACs", "sIPs", "rIPs", "protocol",
)
TIMING_COLUMNS: tuple[str, ...] = (
    "startDate", "endDate", "start", "end", "startOffset", "endOffset", "duration",
)
NUMERIC_FEATURES: tuple[str, ...] = (
    # 46 columns of flow statistics
    "sPackets", "rPackets",
    "sBytesSum", "rBytesSum", "sBytesMax", "rBytesMax",
    "sBytesMin", "rBytesMin", "sBytesAvg", "rBytesAvg",
    "sLoad", "rLoad",
    "sPayloadSum", "rPayloadSum", "sPayloadMax", "rPayloadMax",
    "sPayloadMin", "rPayloadMin", "sPayloadAvg", "rPayloadAvg",
    "sInterPacketAvg", "rInterPacketAvg",
    "sttl", "rttl",
    "sAckRate", "rAckRate", "sUrgRate", "rUrgRate",
    "sFinRate", "rFinRate", "sPshRate", "rPshRate",
    "sSynRate", "rSynRate", "sRstRate", "rRstRate",
    "sWinTCP", "rWinTCP",
    "sFragmentRate", "rFragmentRate",
    "sAckDelayMax", "rAckDelayMax",
    "sAckDelayMin", "rAckDelayMin",
    "sAckDelayAvg", "rAckDelayAvg",
)
LABEL_COLUMN: str = "state"

# ---------------------------------------------------------------------------
# Label vocabulary

#: Normalisation of the raw ``state`` values observed across the three
#: vendors into a canonical upper-case label.
LABEL_NORMALISER: dict[str, str] = {
    "BENIGN": "BENIGN",
    "ACKFLOOD": "ACKFLOOD",
    "ACKPFLOOD": "ACKPFLOOD",
    "ARP": "ARP",
    "FRAGGLE": "FRAGGLE",
    "Fraggle": "FRAGGLE",
    "ICMPBIG": "ICMPBIG",
    "ICMPFLOOD": "ICMPFLOOD",
    "ICMPNOTREACH": "ICMPNOTREACH",
    "ICMPNOTREATH": "ICMPNOTREACH",   # observed typo
    "ICMPREDIRECT": "ICMPREDIRECT",
    "LAND": "LAND",
    "NMAP": "NMAP",
    "PINGOFDEATH": "PINGOFDEATH",
    "PORTSCAN": "PORTSCAN",
    "ROUTEIP": "ROUTEIP",
    "SMURF": "SMURF",
    "Smurf": "SMURF",
    "SYN": "SYNFLOOD",
    "TCP": "TCPFLOOD",
    "TCPALL": "TCPALL",
    "TCPFIN1": "TCPFIN1",
    "TCPSYNFIN0": "TCPSYNFIN0",
    "TEARDROP": "TEARDROP",
    "WINNUKE": "WINNUKE",
    "WinNuke": "WINNUKE",
}

#: Map each canonical attack name to its category. The assignment follows the
#: attack tools named in the ICS-NAD data paper (Zhou et al., Scientific Data,
#: 2026): Nmap scans are reconnaissance, Hping3 floods and malformed packets are
#: DoS/DDoS, the Netwox attacks (oversized ICMP, ICMP redirect and unreachable,
#: manipulated routing messages, wrong TCP flags) are FDI, and ARP poisoning is
#: MitM. TCPALL occurs only in skipped files.
ATTACK_CATEGORIES: dict[str, str] = {
    "BENIGN":        "benign",
    "NMAP":          "reconnaissance",
    "PORTSCAN":      "reconnaissance",
    "ROUTEIP":       "fdi",
    "TCPALL":        "fdi",
    "TCPFIN1":       "fdi",
    "TCPSYNFIN0":    "fdi",
    "ACKFLOOD":      "dos_ddos",
    "ACKPFLOOD":     "dos_ddos",
    "SYNFLOOD":      "dos_ddos",
    "TCPFLOOD":      "dos_ddos",
    "ICMPFLOOD":     "dos_ddos",
    "FRAGGLE":       "dos_ddos",
    "SMURF":         "dos_ddos",
    "PINGOFDEATH":   "dos_ddos",
    "WINNUKE":       "dos_ddos",
    "TEARDROP":      "dos_ddos",
    "LAND":          "dos_ddos",
    "ICMPBIG":       "fdi",
    "ICMPNOTREACH":  "fdi",
    "ICMPREDIRECT":  "fdi",
    "ARP":           "mitm",
}

#: Files to skip. Four Siemens files and one ABB file ship without a
#: ``state`` column, and the nine "(1)" files are copies of other files.
SKIPPED_FILES: frozenset[str] = frozenset({
    "ABB_land_faster_0715_part1.csv",
    "Siemens_tcpall0_0709.csv",
    "Siemens_tcpfin1_0709.csv",
    "Siemens_tcpsynfin0_0709.csv",
    "Siemens_teardrop_0709.csv",
    "ABB_pingofdeath_0715_ (1).csv",
    "ABB_portscan_0715 (1).csv",
    "ABB_tcpall0_0715(1).csv",
    "Siemens_tcpsynfin0_0709 (1).csv",
    "Schneider_ackflood_faster_0723_part1(1).csv",
    "Schneider_synflood_faster_0723_part1(1).csv",
    "Siemens_ackflood_faster_0723_part1(1).csv",
    "Siemens_LONG_icmpflood_fast_1_01(1).csv",
    "Siemens_LONG_tcpflood_fast_1_01(1).csv",
})

VENDORS: tuple[str, ...] = ("ABB", "Schneider", "Siemens")

# ---------------------------------------------------------------------------
# Catalogue of CSV files

_DATE_RE = re.compile(r"_(\d{4})")   # matches _MMDD anywhere in the filename
_LONG_RE = re.compile(r"_LONG_", flags=re.IGNORECASE)


_LARGE_THRESHOLD_BYTES: int = 100 * 2 ** 20  # 100 MiB: "large" vs "small" capture


@dataclasses.dataclass(frozen=True)
class FileRecord:
    """Metadata for one ICS-NAD CSV file."""

    path: Path
    vendor: str
    attack_hint: str          # attack name parsed from the filename
    capture_date: str         # MMDD string, "LONG" when the capture is multi-attack
    is_large: bool            # True for files of 100 MiB or more (large flood captures)
    size_bytes: int

    @property
    def is_long(self) -> bool:
        """Backwards-compatible alias for :attr:`is_large`."""
        return self.is_large


def _parse_attack_hint(filename: str) -> str:
    """Return the attack keyword from the filename (lowercase, no vendor)."""
    stem = Path(filename).stem.lower()
    stem = re.sub(r"[\s()]+", "", stem)
    # strip vendor prefix
    for v in VENDORS:
        stem = re.sub(rf"^{v.lower()}_", "", stem)
    stem = re.sub(r"long_", "", stem)
    stem = re.sub(r"_fast(er)?", "", stem)
    stem = re.sub(r"_\d{4}.*$", "", stem)
    stem = re.sub(r"_part\d+", "", stem)
    stem = re.sub(r"_\d+_01-?$", "", stem)
    stem = re.sub(r"_\d+_0?1$", "", stem)
    stem = re.sub(r"[-_]+$", "", stem)
    return stem or "unknown"


def _parse_capture_date(filename: str) -> str:
    """Return the MMDD date from the filename, or 'LONG' for the long captures."""
    if _LONG_RE.search(filename):
        return "LONG"
    match = _DATE_RE.search(Path(filename).stem)
    if not match:
        return "unknown"
    return match.group(1)


def load_catalogue(root: Path | str) -> list[FileRecord]:
    """List the usable ICS-NAD CSV files under ``root``."""
    root = Path(root)
    records: list[FileRecord] = []
    for vendor in VENDORS:
        folder = root / vendor
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() != ".csv" or p.name in SKIPPED_FILES:
                continue
            size = p.stat().st_size
            records.append(FileRecord(
                path=p,
                vendor=vendor,
                attack_hint=_parse_attack_hint(p.name),
                capture_date=_parse_capture_date(p.name),
                is_large=size >= _LARGE_THRESHOLD_BYTES,
                size_bytes=size,
            ))
    return records


# ---------------------------------------------------------------------------
# CSV reading

_READ_COLUMNS: list[str] = list(NUMERIC_FEATURES) + [LABEL_COLUMN]


def read_csv(path: Path) -> pd.DataFrame:
    """Read one ICS-NAD CSV, returning numeric features and the normalised label.

    The 7 identifier columns and 7 timing columns are discarded. Rows whose
    label is not in :data:`LABEL_NORMALISER` are dropped (empty-label rows
    appear in a handful of files).
    """
    frame = pd.read_csv(
        path,
        usecols=lambda c: c in _READ_COLUMNS,
        dtype=str,            # read as string to tolerate the mixed types
        low_memory=False,
    )
    for column in NUMERIC_FEATURES:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        else:                                                        # pragma: no cover
            frame[column] = np.nan
    frame[LABEL_COLUMN] = frame[LABEL_COLUMN].fillna("").map(LABEL_NORMALISER)
    frame = frame[frame[LABEL_COLUMN].notna()]
    frame[list(NUMERIC_FEATURES)] = frame[list(NUMERIC_FEATURES)].fillna(0.0)
    return frame[list(NUMERIC_FEATURES) + [LABEL_COLUMN]].reset_index(drop=True)


def iter_frames(records: Iterable[FileRecord]) -> Iterator[tuple[FileRecord, pd.DataFrame]]:
    """Yield ``(record, frame)`` pairs for each catalogue record."""
    for record in records:
        yield record, read_csv(record.path)


# ---------------------------------------------------------------------------
# Partitioning

@dataclasses.dataclass(frozen=True)
class CrossVendorConfig:
    """Rules for a cross-vendor transfer split.

    One vendor is held out as the test target; the other two are mixed to
    form training and validation.
    """

    held_out: str                     # vendor whose files form the test partition
    val_fraction: float = 0.15        # share of non-held-out files used for validation
    include_large: bool = False       # include the ``is_large`` captures (floods only)
    seed: int = 20270111


def assign_cross_vendor(catalogue: list[FileRecord],
                        config: CrossVendorConfig) -> dict[str, list[FileRecord]]:
    """Split the catalogue by vendor for a cross-vendor transfer experiment."""
    if config.held_out not in VENDORS:
        raise ValueError(f"held_out must be one of {VENDORS}; got {config.held_out!r}")
    rng = np.random.default_rng(config.seed)
    partitions: dict[str, list[FileRecord]] = {"train": [], "val": [], "test": []}
    for record in catalogue:
        if record.is_large and not config.include_large:
            continue
        if record.vendor == config.held_out:
            partitions["test"].append(record)
    strata: dict[tuple[str, str], list[FileRecord]] = {}
    for record in catalogue:
        if record.is_large and not config.include_large:
            continue
        if record.vendor == config.held_out:
            continue
        strata.setdefault((record.vendor, record.attack_hint), []).append(record)
    for stratum in strata.values():
        order = rng.permutation(len(stratum))
        split = max(1, int(round(len(stratum) * config.val_fraction)))
        for idx, pos in enumerate(order):
            partition = "val" if idx < split and len(stratum) > 1 else "train"
            partitions[partition].append(stratum[int(pos)])
    return partitions


@dataclasses.dataclass(frozen=True)
class ChronoConfig:
    """Rules for the within-vendor chronological split (secondary analysis)."""

    vendor: str
    train_dates: tuple[str, ...]
    val_dates: tuple[str, ...]
    test_dates: tuple[str, ...]


DEFAULT_CHRONO: dict[str, ChronoConfig] = {
    "ABB": ChronoConfig("ABB", ("0715",), ("0716",), ("LONG",)),
    "Schneider": ChronoConfig("Schneider", ("0710",), ("0710",), ("0723",)),
    "Siemens": ChronoConfig("Siemens", ("0709",), ("0710",), ("LONG",)),
}


def assign_chronological(catalogue: list[FileRecord],
                         config: ChronoConfig) -> dict[str, list[FileRecord]]:
    """Within one vendor, assign files to train/val/test by capture date."""
    partitions: dict[str, list[FileRecord]] = {"train": [], "val": [], "test": []}
    v_files = [r for r in catalogue if r.vendor == config.vendor]
    for record in v_files:
        if record.capture_date in config.train_dates and not record.is_large:
            partitions["train"].append(record)
        elif record.capture_date in config.val_dates and not record.is_large:
            partitions["val"].append(record)
        elif record.capture_date in config.test_dates or record.is_large:
            partitions["test"].append(record)
    return partitions


def summary(records: Iterable[FileRecord]) -> dict:
    """Lightweight summary used for sanity-checking a partition."""
    records = list(records)
    return {
        "files": len(records),
        "size_mb": round(sum(r.size_bytes for r in records) / 2 ** 20, 1),
        "by_vendor": {v: sum(1 for r in records if r.vendor == v) for v in VENDORS},
        "attack_hints": sorted({r.attack_hint for r in records}),
    }
