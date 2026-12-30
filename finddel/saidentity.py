"""The confident identity of every record that is part of a split read, by (read name, contig, position, strand).

An SA tag entry carries NM and a CIGAR but neither the mismatch positions nor the qualities of its segment, so the
identity an entry can be judged at is only "observed + a credit" (`signals._sa_evidence_identities`), the rule that was
too coarse for alignment records (DESIGN "Alignment records: the identity over the confident bases"). The segment's own
RECORD is in the BAM and carries MD and base qualities: `signals.confident_identity` of that record is the segment's
value, and the one `alignment_defines_junction` compares for the same record (FP_CATALOG M148). This module is the table
that answers by key; it holds state, so a stage that evaluates SA entries on a platform with `confident_q` loads it once
before it forks its workers (they inherit it).

Key: (query name, reference name, 1-based leftmost position, strand "+" / "-"), the fields of an SA entry (SA positions
are 1-based, pysam's `reference_start` is 0-based: +1 at registration). Registered: every mapped, non-secondary record
that carries an SA tag (primaries and supplementaries); the value is `confident_identity(record)`, None when the record
has no confident column. A record that is not in the BAM (the map filter dropped it below the map identity) is not
found: `of` says so, and the caller treats it as no evidence.

This module imports `signals` only inside `load`: `signals` imports it.
"""
from __future__ import annotations

from typing import Iterable, Optional

import pysam

_table: dict = {}
_path: Optional[str] = None          # (real path, contigs) the table was built for
_scope: Optional[tuple] = None


def loaded() -> bool:
    return _path is not None


def size() -> int:
    return len(_table)


def clear() -> None:
    global _path, _scope
    _table.clear()
    _path = None
    _scope = None


def of(qname: str, rname: str, pos1: int, strand: str) -> tuple:
    """(found, value): found False when no record of the BAM has this key; value None for a record without a
    confident column."""
    k = (qname, rname, pos1, strand)
    if k in _table:
        return True, _table[k]
    return False, None


def _register(aln: pysam.AlignedSegment, confident_identity) -> None:
    if aln.is_unmapped or aln.is_secondary or not aln.has_tag("SA"):
        return
    _table[(aln.query_name, aln.reference_name, aln.reference_start + 1, "-" if aln.is_reverse else "+")] = \
        confident_identity(aln)


def load(bam_path: str, contigs: Optional[Iterable[str]] = None) -> int:
    """Build the table from ``bam_path`` (one pass over the whole file, or over ``contigs``; then, for the SA entries of
    those records that point to another contig, one lookup of the partner record at its position, so that a lookup
    never misses a record that IS in the BAM). Loading the same BAM (and contigs) again is a no-op, another one
    replaces the table. Returns the number of records registered."""
    global _path, _scope
    from .signals import confident_identity, _parse_sa
    import os
    real = os.path.realpath(bam_path)
    scope = None if contigs is None else tuple(sorted(set(contigs)))
    if _path == real and _scope == scope:
        return len(_table)
    clear()
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        if scope is None:
            for aln in bam.fetch(until_eof=True):
                _register(aln, confident_identity)
        else:
            have = set(scope)
            far = []
            for c in scope:
                for aln in bam.fetch(c):
                    if aln.is_unmapped or aln.is_secondary or not aln.has_tag("SA"):
                        continue
                    _register(aln, confident_identity)
                    for rname, pos0, strand, _cig, _mq in _parse_sa(aln.get_tag("SA")):
                        if rname not in have:
                            far.append((aln.query_name, rname, pos0, strand))
            for q, rname, pos0, strand in far:
                if (q, rname, pos0 + 1, strand) in _table:
                    continue
                try:
                    it = bam.fetch(rname, pos0, pos0 + 1)
                    for aln in it:
                        if aln.query_name == q and aln.reference_start == pos0:
                            _register(aln, confident_identity)
                except ValueError:
                    pass
    _path, _scope = real, scope
    return len(_table)
