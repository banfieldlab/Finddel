"""Extract long-InDel evidence from long-read alignments.

Three signal kinds per read. ALL coordinates are 1-based (rule 2026-09-15): intervals are closed (pos = first
affected base, end = last affected base); insertion positions are the base BEFORE the inserted sequence (= VCF POS);
CLIP_R = last aligned base (reads leave after it), CLIP_L = first aligned base (reads re-enter at it). pysam values
(0-based half-open) are converted here and nowhere else.
- CIGAR_DEL / CIGAR_INS: D or I operations >= min_size inside the alignment.
- CLIP_L / CLIP_R: soft (or hard) clip at the left / right end of the aligned block,
  with the clipped query sequence when available (soft clips only).
- SPLIT_DEL / SPLIT_INS / SPLIT_REP: derived from the SA tag of a primary alignment when the
  supplementary segment is on the same contig and strand. The gap between the two reference
  intervals is the deleted length (size), the gap between the two query intervals the inserted
  length (ins_size); both >= 50 bp = replacement (SPLIT_REP).
- CIGAR_REP: a D and an I of >= 50 bp adjacent in one CIGAR (<= 50 bp of M between) = replacement
  seen inside one read; size = deleted bp, ins_size = inserted bp.
- SPLIT_XCTG: the clipped part of the read continues on another contig (partner column "D:Q:strand:junction").
  Alternative-allele contigs produced by the assembler are found through these links (finddel/xcontig.py).
- SPLIT_INV_A / SPLIT_INV_B: same-contig, opposite-strand SA with < 50 bp of query gap = one junction of a
  pure inversion of [A, B): junction A joins two reference ENDs (upstream flank end A, segment end B), junction B
  joins two reference STARTs (segment start A, downstream flank start B). pos = A, end = B, size = B - A.

A supplementary segment with MAPQ < min_mapq defines NO junction (shuai, 2026-09-18). The aligner itself declares
such a placement arbitrary: on susan 3_C / 4_C / 604_C a 321-1,292 bp SA segment inside a 6-copy IS-like repeat was
dropped on a copy 1-2 Mb from the primary, and "primary at X + supplementary at Y" became a SPLIT_DEL of 2 Mb with
mapq = min(60, 0). Such SA entries yield no SPLIT_* signal of any kind (not even SPLIT_XCTG) and do not explain the
clip they cover: the read keeps its CLIP at the primary's edge (which IS uniquely placed) with the whole remainder as
tail, exactly like a read whose remainder got no supplementary alignment at all. Primaries below min_mapq are
dropped earlier by alignment_ok(), so every signal a primary yields has MAPQ >= min_mapq.

The same treatment for a supplementary segment whose PLACED BLOCK has another copy on the contig (round 13, the
split-read side of round 12's rule for landings; `block_is_repeat`, i.e. `RefIndex.block_is_repeat`: another locus
of the contig covers the block within 100 bp at identity >= 0.95). MAPQ is not enough: copies of an IS family are
1-3 % apart, and a read of another genome whose copy is 0.3 % from ONE host copy is placed on it at MAPQ 23-60 with
its other segment on a second copy; on the IS-family simulation those reads made `SPLIT_REP` rows of 106-182 kb
between two copies, with 18-182 reads. A segment that lies wholly inside a copy says nothing about where the read
continues on THIS contig, whatever its MAPQ. Cross-contig segments (SPLIT_XCTG) are not tested: their junction
coordinate is the primary's edge.

The same rule for the PRIMARY's own terminal blocks (shuai 2026-09-23, the CPR stress test, M27 / M28 of
docs/FP_CATALOG.md): the alignment is cut into contiguous blocks at every D / I / N of >= min_size bp, blocks joined
by an insertion only form one unit (an I consumes no reference: the block beyond it is placed by its neighbour, not
chosen among copies; a D / N is that choice), and a unit at either END of the alignment whose reference span has
another copy on the contig (`block_is_repeat`) is stripped:
its read bases join the clip on that side, the alignment "begins" at the next block, and a read whose blocks are
all repeat copies yields nothing. No base of such a block is anchored in unique sequence, so neither the clip
beyond it nor the indel beside it names a junction of this contig: reads of other genomes carrying an IS family
align INSIDE one host copy at MAPQ 60 (the copies are 0.4-0.9 % apart) with their own flanks clipped, and made
one-sided BNDs at copy boundaries; a read that begins inside an IS copy inserted 2.9 kb from a copy of its family
is aligned with the IS on that copy and the host between as a 2,947 bp CIGAR deletion, which is the insertion
misread. Stripped, that read is a clip of the IS at the insertion site (and, with its unique flank as a
supplementary, a SPLIT_INS crossing the whole insertion). A block in the MIDDLE of an alignment, between two
unique blocks, is placed by its neighbours and is not tested. Only reads that could yield a signal (a clip of
>= min_clip, an indel of >= min_size, an SA tag) are tested, and only their two terminal units. A read whose
primary is entirely a repeat copy but whose same-contig supplementary segment is not speaks through that segment
(`primary_in_repeat`: the supplementary record counts like a primary, its SA segment being the repeat block).
"""
from __future__ import annotations

import array
import math
import re
import weakref
from dataclasses import dataclass, asdict
from functools import lru_cache
from typing import Callable, Iterable, Iterator, Optional

import numpy as np
import pysam

from . import platform, saidentity
from .confseq import encode_unconfident

# (contig, block start 0-based, block end exclusive) -> does the reference block have another copy on that contig?
BlockTest = Callable[[str, int, int], bool]
# (contig, block start 0-based, block end exclusive) -> the reference bases of the block (None when unavailable)
BlockSeq = Callable[[str, int, int], Optional[str]]

CIGAR_DEL, CIGAR_INS, CLIP_L, CLIP_R, SPLIT_DEL, SPLIT_INS, SPLIT_REP, CIGAR_REP = (
    "CIGAR_DEL", "CIGAR_INS", "CLIP_L", "CLIP_R", "SPLIT_DEL", "SPLIT_INS", "SPLIT_REP", "CIGAR_REP",
)
SPLIT_INV_A, SPLIT_INV_B = "SPLIT_INV_A", "SPLIT_INV_B"   # inversion junctions: at A (both segments' ref ENDs), at B (both ref STARTs)
SPLIT_DUP = "SPLIT_DUP"   # same-strand segments whose reference order is reversed relative to the read: tandem duplication / circular junction
SPLIT_XCTG = "SPLIT_XCTG"  # the clipped part of the read continues on ANOTHER contig (alternative-allele contig, shared element, ...)
REP_MIN = 50  # a replacement needs both the deleted and the inserted part to be >= this
JUNCTION_FLANK = 500  # read bases kept on each side of a deletion / replacement junction (Signal.junction_seq)

# pysam cigar op codes
_M, _I, _D, _N, _S, _H, _P, _EQ, _X = range(9)
_OP_CHAR = "MIDNSHP=X"
_CONSUME_REF = {_M, _D, _N, _EQ, _X}
_CONSUME_QRY = {_M, _I, _S, _EQ, _X}

_CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")


@dataclass
class Signal:
    contig: str
    pos: int            # 1-based: first affected base (DEL/REP/INV), base before the insertion (INS), breakpoint base (clips)
    kind: str
    size: int           # event size in bp (clip length for CLIP_*)
    read_id: str
    strand: str         # '+' or '-'
    mapq: int
    end: Optional[int] = None      # 1-based last affected base for DEL/REP/INV-like events
    clip_seq: Optional[str] = None  # clipped query sequence for CLIP_*, inserted sequence for CIGAR_INS / CIGAR_REP / SPLIT_INS / SPLIT_REP / SPLIT_DUP (the bases between the two segments)
    identity: Optional[float] = None  # alignment identity of the read's primary alignment, event gaps (>= 50 bp) excluded
    ins_size: Optional[int] = None    # inserted bp for SPLIT_*/CIGAR_REP (size = deleted bp); None for other kinds
    partner: Optional[str] = None     # SPLIT_XCTG only: "D:Q:strand:junction" = partner contig, position on it, SA strand, END/START of the primary
    clip_conf: Optional[str] = None   # platform `confident_q` > 0 only: the unconfident bases (Phred < confident_q) of `clip_seq`, as 0-based
    #   half-open intervals "start-end,start-end" of clip_seq's own indices ("" = all confident; None = no mask: SPLIT_* inserts, no
    #   qualities). Set for CLIP_L / CLIP_R / CIGAR_INS / CIGAR_REP. The extend stage wraps the tail it reads in a ConfSeq with this mask.
    junction_seq: Optional[str] = None  # CIGAR_DEL / SPLIT_DEL / CIGAR_REP / SPLIT_REP only: the read's own bases JUNCTION_FLANK
    #   on each side of the junction (REP: from before the left junction to after the right one, insert included), stored
    #   orientation. candidates.big_events aligns it to another placement's junction haplotype to decide whether two
    #   (pos, end) placements are one event (shuai, 2026-09-18: merge by aligning reads, not by a distance tolerance).

    def to_row(self) -> dict:
        row = asdict(self)
        if row["clip_conf"] is None:      # the mask column exists only on a platform with `confident_q` (a hifi row is unchanged)
            del row["clip_conf"]
        return row


def _parse_sa(sa: str) -> list[tuple[str, int, str, str, int]]:
    """SA:Z:rname,pos,strand,CIGAR,mapQ,NM; -> [(rname, pos0, strand, cigar, mapq), ...]"""
    out = []
    for item in sa.strip(";").split(";"):
        if not item:
            continue
        rname, pos, strand, cigar, mapq, _nm = item.split(",")[:6]
        out.append((rname, int(pos) - 1, strand, cigar, int(mapq)))
    return out


def _sa_identities(sa: str) -> list[Optional[float]]:
    """Per SA entry (same order as `_parse_sa`): the segment's identity (`segment_identity`, event gaps excluded, as
    `read_identity`), None without NM.
    A supplementary placed at 82 % identity (MAPQ 60: nothing else matched) is no junction of this read (2026-09-24,
    the near stress set: two reads of an inserted IS carried a 233 kb SPLIT_DEL to a segment with NM 334 / 1863)."""
    out = []
    for item in sa.strip(";").split(";"):
        if not item:
            continue
        f = item.split(",")
        try:
            nm = int(f[5])
        except (IndexError, ValueError):
            out.append(None); continue
        out.append(segment_identity(nm, f[3]))
    return out


def _identity_of_ops(nm: int, ops, gap_min: int = 50) -> Optional[float]:
    """(aligned columns - mismatches - small indel bases) / aligned columns of an alignment given its NM and its CIGAR
    operations [(op character, length)]: I / D operations >= gap_min bp (the InDel events themselves) are excluded
    from both numerator and denominator. The ONE identity formula of alignments (`read_identity`) and SA segments
    (`segment_identity`); None without aligned columns."""
    m = small = big = 0
    for op, n in ops:
        if op in ("M", "=", "X"):
            m += n
        elif op in ("I", "D"):
            if n >= gap_min:
                big += n
            else:
                small += n
    cols = m + small
    if cols == 0:
        return None
    mism = max(nm - small - big, 0)
    return (cols - mism - small) / cols


def segment_identity(nm: int, cigar: str) -> Optional[float]:
    """The identity of one SA segment from its NM and CIGAR string, by `read_identity`'s formula (`_identity_of_ops`):
    the same number for the supplementary record the entry names. It was 1 - NM / aligned query bases, which counted
    the segment's own event gaps as errors: a supplementary carrying a 2,541 bp deletion in its CIGAR (stress_circle
    s3 sim18828_c9, NM 2548) scored -0.13 and was refused as a junction (FP_CATALOG M148)."""
    return _identity_of_ops(nm, ((op, int(n)) for n, op in _CIGAR_RE.findall(cigar)))


_PHRED_ERR = 10.0 ** (-np.arange(256) / 10.0)    # predicted error of a base by its Phred quality


def _quality_error(quals) -> float:
    """Mean predicted error 10^(-Q/10) over base qualities (an array of Phred values; non-empty)."""
    q = np.frombuffer(quals, dtype=np.uint8) if isinstance(quals, (array.array, bytes)) else np.asarray(quals, dtype=np.uint8)
    return float(np.bincount(q, minlength=256) @ _PHRED_ERR) / len(q)


def _indel_credit(ops, gap_min: int = 50) -> float:
    """(small indel bases - small indel events) / aligned columns over CIGAR operations [(op character, length)], the
    columns of `_identity_of_ops`: what turns the base-counting identity into the event-counting one (a homopolymer
    error of 3 bases is ONE error of the read, the basecaller's quality predicts events)."""
    m = small = events = 0
    for op, n in ops:
        if op in ("M", "=", "X"):
            m += n
        elif op in ("I", "D") and n < gap_min:
            small += n
            events += 1
    cols = m + small
    return (small - events) / cols if cols else 0.0


def _bound(quality_term: float) -> float:
    """The part of a QUALITY-derived predicted error that a relatedness bar credits (platform `credit_confidence`;
    DESIGN "The credit is half of the prediction"): the lower bound of the molecule's identity, not its estimate."""
    return quality_term * platform.active().credit_confidence


_MD_NUM_RE = re.compile(r"\d+")                          # MD tag: the runs of matches
_MD_GROUP_RE = re.compile(r"\^[A-Za-z]+|[A-Za-z]")       # ... and the groups between them: a deletion | a mismatch
_QCONS = np.zeros(9, dtype=bool)
_QCONS[[_M, _I, _S, _EQ, _X]] = True        # CIGAR operations that consume the stored query
_MDCONS = np.zeros(9, dtype=bool)
_MDCONS[[_M, _D, _EQ, _X]] = True           # ... and those the MD tag walks along (aligned reference bases)


def has_mismatch_evidence(aln: pysam.AlignedSegment) -> bool:
    """Can `confident_identity` locate this record's mismatches: an MD tag, or a CIGAR without M operations (spelled
    with =/X)? An M-form CIGAR without MD hides them."""
    return aln.has_tag("MD") or not any(op == _M for op, _n in aln.cigartuples or ())


def _md_mismatch_offsets(md: str) -> np.ndarray:
    """Offsets of the mismatches along the reference bases an MD tag walks (aligned and deleted bases, in order). An MD
    string alternates a number and one group (a mismatch letter, or "^" and the deleted bases; "0" between two groups),
    so the offsets are cumulative sums of the numbers and of the group lengths."""
    nums = _MD_NUM_RE.findall(md)
    groups = _MD_GROUP_RE.findall(md)
    if not groups:
        return np.zeros(0, dtype=np.int64)
    v = np.asarray(nums[:len(groups)], dtype=np.int64)                     # number before each group
    glen = np.fromiter(map(len, groups), dtype=np.int64, count=len(groups))
    caret = np.fromiter((g[0] == "^" for g in groups), dtype=bool, count=len(groups))
    used = glen - caret                                                    # reference bases the group walks
    pos = np.cumsum(v) + np.cumsum(used) - used                            # offset of the group's first base
    return pos[~caret]


def confident_identity(aln: pysam.AlignedSegment, gap_min: int = 50, without: Optional[list] = None) -> Optional[float]:
    """The identity of an alignment record counted over its CONFIDENT bases (platform `confident_q`; DESIGN "Alignment
    records: the identity over the confident bases"): columns = aligned query bases (M / = / X) of Phred >= confident_q
    + the counted small indel events; errors = mismatches at confident bases + small insertion events (< gap_min)
    whose inserted bases and the two flanking query bases are all confident + small deletion events whose two
    flanking query bases are confident; identity = 1 - errors / columns. Indels >= gap_min are event gaps, not
    counted (as in `read_identity`); soft clips are no columns. Mismatches come from the MD tag (or the X operations
    of an =/X CIGAR). ``without``: stripped repeat blocks (`_strip_repeat_ends`'s tuples; the CIGAR operation range
    of each is left out, the blocks `_identity_without` leaves out). None without base qualities, without a
    confident column, or when the mismatches cannot be located (`has_mismatch_evidence`: M-form CIGAR without MD)."""
    q = aln.query_qualities
    cig = aln.cigartuples
    if q is None or len(q) == 0 or not cig:
        return None
    t = platform.active().confident_q
    has_md = aln.has_tag("MD")
    if not has_md and any(op == _M for op, _n in cig):
        return None
    Q = np.frombuffer(q, dtype=np.uint8)
    L = len(Q)
    ops = np.asarray(cig, dtype=np.int64)
    op, n = ops[:, 0], ops[:, 1]
    qlen = n * _QCONS[op]
    qs = np.cumsum(qlen) - qlen                       # stored-query start of each operation
    mdlen = n * _MDCONS[op]
    mds = np.cumsum(mdlen) - mdlen                    # MD-walk start of each operation
    keep = np.ones(len(cig), dtype=bool)
    for b in without or ():
        keep[b[0]:b[1] + 1] = False
    C = np.concatenate(([0], np.cumsum(Q >= t)))      # confident bases up to a query offset
    aligned = keep & ((op == _M) | (op == _EQ) | (op == _X))
    qe = np.minimum(qs + n, L)
    cols = int((C[qe[aligned]] - C[np.minimum(qs[aligned], L)]).sum())
    err = 0
    if has_md:
        mo = _md_mismatch_offsets(aln.get_tag("MD"))
        if len(mo):
            bi = np.searchsorted(mds, mo, side="right") - 1
            ok = (bi >= 0) & ((op[bi] == _M) | (op[bi] == _EQ) | (op[bi] == _X)) & (mo < mds[bi] + n[bi]) & keep[bi]
            qp = qs[bi[ok]] + (mo[ok] - mds[bi[ok]])
            err += int((Q[np.minimum(qp, L - 1)] >= t).sum())
    else:
        xs = keep & (op == _X)
        err += int((C[qe[xs]] - C[np.minimum(qs[xs], L)]).sum())
    ev = keep & ((op == _I) | (op == _D)) & (n < gap_min)
    if ev.any():
        lo = np.maximum(qs[ev] - 1, 0)
        hi = np.minimum(qs[ev] + np.where(op[ev] == _I, n[ev], 0) + 1, L)
        n_ev = int(((hi > lo) & (C[hi] - C[lo] == hi - lo)).sum())
        cols += n_ev
        err += n_ev
    if cols == 0:
        return None
    return 1.0 - err / cols


def evidence_identity(aln: pysam.AlignedSegment, idt: Optional[float], without: Optional[list] = None) -> Optional[float]:
    """The value of the relatedness bars for an alignment whose observed identity is ``idt``: ``idt`` itself on a
    platform without the credit (the hifi profile: the very same object). With `confident_q` (ont): the identity over
    the record's confident bases (`confident_identity`; ``without`` = the stripped repeat blocks it leaves out), which
    does not read ``idt``; a record with no confident base (or no base qualities) is no evidence of anything and
    gets 0.0, below every cut (`identity_ok` would pass a None)."""
    prof = platform.active()
    if prof.confident_q:
        v = confident_identity(aln, without=without)
        return 0.0 if v is None else v
    return idt


def estimated_identity(aln: pysam.AlignedSegment, idt: Optional[float], without: Optional[list] = None) -> Optional[float]:
    """The REPORTED identity of an alignment record (EST_ID_MEDIAN, LOW_IDENTITY's reading): with `confident_q` the
    identity over the confident bases (None when there is none; the estimate and the bar's value are one number);
    ``idt`` itself without `confident_q`."""
    prof = platform.active()
    if prof.confident_q:
        return confident_identity(aln, without=without)
    return idt


def quality_evidence_identity(idt: Optional[float], quals, whole: bool = False) -> Optional[float]:
    """`evidence_identity` for an identity measured over a stretch of the read that is not a pysam alignment (refine's
    anchor identity, a mappy hit of the anchor against the reference): ``idt`` + the mean predicted error of the
    stretch's base qualities ``quals`` (the indel-events term is not available there). ``idt`` itself on a platform
    without the credit, without an identity or without qualities. The prediction is credited at `credit_confidence`
    (the bound); ``whole=True`` credits all of it (the estimate, for what is reported)."""
    if idt is None or quals is None or len(quals) == 0 or not platform.active().error_credit:
        return idt
    qe = _quality_error(quals)
    return min(1.0, idt + (qe if whole else _bound(qe)))


def _sa_evidence_identities(aln: pysam.AlignedSegment, sa: str, ids: list) -> list:
    """`ids` (`_sa_identities` of the SA tag ``sa``) with the error credit of each entry, for the relatedness bars. An SA
    entry holds no qualities (NM and CIGAR only): the quality term is the mean predicted error over ALL bases the
    record at hand holds (``aln.query_qualities``), an approximation that takes the read's error rate as a property of
    the read, not of the segment; the indel term comes from the entry's own CIGAR. ``ids`` itself without the credit.
    With `confident_q` (ont) and a loaded `saidentity` table (a stage loads it: `load_sa_identities`) each entry's value
    is instead the confident identity of its own RECORD (DESIGN "SA entries read their record's confident identity"):
    0.0 (no evidence) for an entry whose record is not in the BAM or has no confident column. Without a loaded table the
    rule above stays."""
    prof = platform.active()
    if prof.confident_q and saidentity.loaded():
        out = []
        for rname, spos, sstrand, _cig, _mq in _parse_sa(sa):
            found, v = saidentity.of(aln.query_name, rname, spos + 1, sstrand)     # _parse_sa positions are 0-based
            out.append(v if found and v is not None else 0.0)
        return out
    if not prof.error_credit:
        return ids
    q = aln.query_qualities
    if q is None or len(q) == 0:
        return ids
    qe = _bound(_quality_error(q))
    out = []
    k = 0
    for item in sa.strip(";").split(";"):
        if not item:
            continue
        idt = ids[k]
        k += 1
        if idt is None:
            out.append(None)
            continue
        cig = item.split(",")[3]
        out.append(min(1.0, idt + qe + _indel_credit((op, int(n)) for n, op in _CIGAR_RE.findall(cig))))
    return out


def identity_ok(identity: Optional[float], min_identity: Optional[float]) -> bool:
    """The analysis identity rule, one comparison for every reader: an alignment (or SA segment) whose identity is
    below ``min_identity`` is not evidence (alignment_ok) / defines no junction (round 18 (e)); an untested identity
    (no NM) or no rule (None) passes."""
    return min_identity is None or identity is None or identity >= min_identity


def _needs_repeat_strip(aln: pysam.AlignedSegment, cig: list, min_clip: int, min_size: int) -> bool:
    """Does the repeat-copy test look at this alignment's blocks at all (an SA, a clip >= min_clip or an indel >=
    min_size: a read whose alignment is one unbroken block anchors itself)?"""
    return aln.has_tag("SA") or any((op in (_S, _H) and n >= min_clip) or (op in (_D, _I) and n >= min_size) for op, n in cig)


def _anchored(aln: pysam.AlignedSegment, block_is_repeat: Optional[BlockTest], block_seq: Optional[BlockSeq],
              min_size: int, min_clip: int) -> tuple:
    """(identity, anchored, gone): `anchored_identity` plus the stripped blocks the identity left out (None when none
    were, or when `block_seq` is absent, the case where `_identity_without` returns the whole alignment's identity),
    which `evidence_identity` leaves out of the confident bases the same way."""
    idt = read_identity(aln)
    cig = aln.cigartuples or []
    gone_ev = None
    if block_is_repeat is not None and _needs_repeat_strip(aln, cig, min_clip, min_size):
        stripped = _strip_repeat_ends(cig, aln.reference_start, aln.reference_name, block_is_repeat, min_size)
        if stripped is None:
            return idt, False, None
        _cig, _ref, gone = stripped
        if gone:
            idt = _identity_without(aln, gone, block_seq, min_size)
            if block_seq is not None:
                gone_ev = gone
    return idt, True, gone_ev


def anchored_identity(aln: pysam.AlignedSegment, block_is_repeat: Optional[BlockTest] = None,
                      block_seq: Optional[BlockSeq] = None, min_size: int = 50, min_clip: int = 200) -> tuple:
    """(identity, anchored): the identity `signals_from_read` scores this alignment at, `read_identity` (the event
    gaps excluded) measured over the blocks anchored in unique sequence when the reference is given
    (`_strip_repeat_ends` + `_identity_without`: a terminal or internal block lying inside a repeat copy is a copy of
    another locus, not this read's identity to this one, M27 / M61); anchored False when every block is a repeat copy
    (the read has no anchor here and signals_from_read yields nothing)."""
    idt, anchored, _gone = _anchored(aln, block_is_repeat, block_seq, min_size, min_clip)
    return idt, anchored


def alignment_defines_junction(aln: pysam.AlignedSegment, sa_min_identity: Optional[float],
                               block_is_repeat: Optional[BlockTest] = None, block_seq: Optional[BlockSeq] = None) -> bool:
    """May this alignment record show a junction by the identity rule signals.py applies to it? A primary, a
    supplementary whose primary is on another contig and one whose primary lies in a repeat copy are judged as
    `alignment_ok` / `signals_from_read` judge them: `anchored_identity` (read_identity, event gaps excluded, over the
    anchored blocks) at the analysis identity. Whether the alignment is PLACED is not asked here: a read whose blocks
    all lie in repeat copies is, like one at MAPQ < min_mapq, a read of the breakend's molecule that shows no junction
    of its own (the `placed` set of molecules.windows_from_bam, M119), and its identity is the whole alignment's. Any
    other supplementary is
    read through its primary's SA entry, whose identity is `segment_identity` of this record's NM and CIGAR
    (`_sa_identities`; the same formula as `read_identity`, M148), and below the analysis identity it defines no
    junction (round 18 (e)). The second reader of the BAM (haplotype.read_windows, big-events' read windows) asks
    this, so an alignment signals.py refused cannot enter an allele's consensus: supplementaries since FP_CATALOG
    M122, primaries since M174 (a 0.95-identity primary clipped at the junction counted in SUPPORT and the consensus
    while ID_MIN / LOW_IDENTITY were computed from the reads that have a signal row)."""
    if sa_min_identity is None:
        return True
    if not aln.is_supplementary or primary_elsewhere(aln) or primary_in_repeat(aln, block_is_repeat):
        idt, _anch, gone = _anchored(aln, block_is_repeat, block_seq, 50, 200)
        return identity_ok(evidence_identity(aln, idt, gone), sa_min_identity)
    nm = _edit_distance(aln)
    return identity_ok(evidence_identity(aln, None if nm is None else segment_identity(nm, aln.cigarstring or "")),
                       sa_min_identity)


def junction_rules(sa_min_identity: Optional[float], min_mapq: int = 20,
                   block_is_repeat: Optional[BlockTest] = None) -> dict:
    """The SA rules signals.py applies to a read's segments (module docstring: MAPQ, the analysis identity, the
    repeat-copy test), as the keyword set every later reader of the BAM passes on (`gap_rules` of
    haplotype.junction_query / read_windows, refine, molecules): one definition, not a copy per stage."""
    return dict(min_mapq=min_mapq, sa_min_identity=sa_min_identity, block_is_repeat=block_is_repeat)


CHANCE_P = 1e-3   # bridge.error_budget's tail probability: a reading a random string reaches this often is no evidence
_LOG4 = math.log(4.0)


def _log_chance(L: int, e: int) -> float:
    """log of an upper bound on the probability that a uniformly random string of L bases aligns with at most `e`
    edits from one fixed start of a fixed text (free end in the text): the union over edit transcripts with i query
    bases inserted, s substituted and dl text bases skipped (i + s + dl <= e), each fixing its L - i - s matched
    query bases (4^-(L-i-s); the substituted ones are left free, an overcount). With 3e <= L every term is at most
    3 C(L + e, e) 4^(2e - L) and there are at most (e + 1)^3 of them: when that cruder bound already decides, its
    value is returned (kept from the time the sum had (e + 1)^3 / 6 terms; `_log_chance_sum` now takes e + 1)."""
    if 3 * e <= L:
        crude = 3 * math.log(e + 1) + 3 * _lc(L + e, e) + (2 * e - L) * _LOG4
        if crude < math.log(CHANCE_P) - 50.0:
            return crude
    return _log_chance_sum(L, e)


def _lc(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


@lru_cache(maxsize=65536)
def _log_chance_sum(L: int, e: int) -> float:
    """log of sum over i + s + dl <= e (i + s <= L) of C(L, i) C(L, s) C(L + dl, dl) 4^-(L - i - s), the union bound
    of `_log_chance`, in e + 1 terms: with k = i + s the query side is sum_{i + s = k} C(L, i) C(L, s) = C(2L, k)
    (Vandermonde; every split of k <= L is in the sum) and the text side is sum_{dl <= e - k} C(L + dl, dl) =
    C(L + e - k + 1, e - k) (the hockey-stick identity). The same value as the triple sum it replaces, which listed
    ~e^3 / 6 terms: a 23.6 kb stretch tried at 0.87 identity (2,603 edits: a Nanopore read's 30 kb of material
    against a 114 kb reference gap, eco AJ6 x AF44 of the held-out pairs) was 2.9e9 terms, 116 GB and two hours in
    one big-events worker; the cruder bound of `_log_chance` does not decide once e / L passes ~0.11, which no
    HiFi block reaches."""
    terms = [_lc(2 * L, k) + _lc(L + e - k + 1, e - k) - (L - k) * _LOG4 for k in range(min(e, L) + 1)]
    top = max(terms)
    return top + math.log(sum(math.exp(t - top) for t in terms))


def by_chance(length: int, edits: int, starts: int) -> bool:
    """A stretch of `length` read bases placed with `edits` edits at one of `starts` places a search tried is a
    placement a random string reaches with probability >= CHANCE_P (`_log_chance` times the places): the read's bases
    do not say the reading is the molecule. The test of `in_place_pieces`' search through the reference gap, which
    tries every place of a gap up to megabases long: random 50-mers come no closer than 16 edits to any stretch of
    1 Mb (measured; their budget is 4-5 edits at 0.98-0.99, the bound for 4 edits in 10 Mb is 1e-14), so at the
    piece floor only reads far below the analysis identity (a budget of ~12 edits at 0.9) reach the bar."""
    return math.log(max(starts, 1)) + _log_chance(max(length, 0), max(edits, 0)) >= math.log(CHANCE_P)


def continuation_owner(material: str, contig: str, a_last: int, b_first: int, id_a: Optional[float],
                       id_b: Optional[float], fetch: Optional[BlockSeq]) -> Optional[tuple[str, int]]:
    """Which of two same-strand reference blocks the read bases between them belong to: ("B", k) when `material` IS
    the reference continuation of the right block B leftwards in place (the k reference bases before b_first),
    ("A", k) when it is the continuation of the left block A rightwards (the k bases after a_last), None otherwise.
    a_last = 1-based last reference base of A, b_first = 1-based first base of B; `fetch` (contig, start 0-based,
    end exclusive) -> reference bases. The anchored form of `in_place_pieces` (the one reading rule; see there).

    minimap2 does not always extend a chain's end into the bases a neighbouring chain left: the 20 kb deletion of
    stress cpr / near s3 (401514-421513) has a split read whose primary ends at 401513 and whose supplementary begins
    at 421591, the 77 read bases between them ref 421514-421590 with 0 edits. Read as aligned, those bases are a
    77 bp insert (SPLIT_REP 401514-421590) and the read's L junction 77 bp past every other read's; read as what they
    are, the read is the deletion. The WHOLE material must be the continuation within the block's own error budget
    (its aligned identity, `bridge.error_budget` with one read), and the continued block must not reach reference
    the other block holds (a copy of the bases before a junction is a tandem duplication's material, not the host).
    B is asked first. Material that is only partly a continuation, novel, or a copy of sequence elsewhere keeps the
    aligner's reading here. When the material continues both blocks (a junction homology), the reading with fewer
    edits wins, B on a tie.

    No chance control here, by measurement: the placement is the one adjacency fixes, and what it decides is below
    the SV floor (whether a few bases at a junction are the block's or a microinsertion). A random 5-mer is within
    the 2-edit budget of a fixed 5 bp continuation one time in four, yet refusing such gaps (`by_chance`) cost
    hostblock_s2 its true INS 488803: the consensus held [..488803][block][3 bases][488809..], the 3 bases being
    ref 488805-488808 with one consensus error; read as novel they made a 5 bp REP of the insertion, and the graph
    then chose the 122 kb false deletion its block's junction reads also fit."""
    if fetch is None or not material:
        return None
    import edlib
    from .bridge import error_budget
    m = material.upper()
    n = len(m)
    best = None
    for side, ident in (("B", id_b), ("A", id_a)):
        k = int(error_budget(n, ident or 0.99, reads=1))
        if side == "B":
            t = (fetch(contig, max(0, b_first - 1 - n - k), b_first - 1) or "").upper()[::-1]
            q = m[::-1]
        else:
            t = (fetch(contig, a_last, a_last + n + k) or "").upper()
            q = m
        if len(t) < n - k:
            continue
        res = edlib.align(q, t, mode="SHW", task="locations", k=k)
        if res["editDistance"] < 0:
            continue
        used = res["locations"][0][1] + 1                                 # reference bases the material spells
        if (b_first - used > a_last) if side == "B" else (a_last + used < b_first):
            if best is None or res["editDistance"] < best[0]:
                best = (res["editDistance"], side, used)
    return None if best is None else (best[1], best[2])


def in_place_pieces(material: str, contig: str, a_last: int, b_first: int, id_a: Optional[float],
                    id_b: Optional[float], fetch: Optional[BlockSeq],
                    block_is_repeat: Optional[BlockTest] = None) -> list[tuple[int, int, int, int]]:
    """The read bases between two same-strand reference blocks A (last base a_last) and B (first base b_first) that
    ARE the reference in place between them: [(q0, q1, r_first, r_last)], material[q0:q1] spelling the 1-based
    reference r_first..r_last with a_last < r_first <= r_last < b_first, in order on both axes. The one reading rule
    of describe (haplotype._host_continuations), the split signals here (`_chain_pieces`) and the read-level
    junction (haplotype.junction_query); everything outside the pieces stays material.

    Two events of one molecule leave a reference spacer between them: prophage_s3 [..401513][421514-421606][422638..]
    (a 20 kb deletion and an IS deletion 93 bp after it, one cell), near_s3 [..875260][877803-878087][IS][878088..]
    (a deletion and an IS insertion 285 bp after it). The aligner places neither spacer (93 bp is below what map-hifi
    seeds; the 285 bp one got no supplementary), so the read and the haplotype read as ONE replacement of the whole
    interval whose insert is the spacer (and the IS), and a record of the wrong type (prophage) or a junction 285 bp
    off the read's own (near). Read as what they are, the pieces are the host and the departures on either side of
    each are the events.

    A piece is (1) the whole material as A's or B's anchored continuation (`continuation_owner`, each block's own
    budget), else (2) a stretch found from one of the four ends that fix where a spacer can sit - the material's
    first or last REP_MIN bases placed in the reference gap W = ref[a_last+1 .. b_first-1], or W's first or last
    REP_MIN bases placed in the material - grown from that end as far as map-hifi's own scoring keeps rising, its
    ends then carried to a boundary of the material or of W within what the probe budget's edits can cost the score
    peak (`_PEAK_LOSS` each) when the whole stretch stays within its budget (a read error in a spacer's last bases
    is no end of the spacer, an error at a probe's edge no offset of its anchor), and accepted when the whole
    stretch is within its error budget (`bridge.error_budget` with one read at the smaller known block identity),
    is no chance (`by_chance` over the 2 (n + |W|) places the four searches try), has no second placement on the
    contig within that budget and is no repeat copy (`block_is_repeat`, when given): a copy of a repeat names no
    position (M61), and map-hifi's repeat test cannot seed a block below ~300 bp, so the placement test scans the
    contig itself; the material on either side is read again the same way. Form (2) is a stretch, not the whole
    material: a continuation form (1) refuses because a few of its bases exceed the block's budget can come back
    through it as a piece plus a remainder below the event floor. REP_MIN is the floor every placed piece of a
    haplotype keeps (describe's `min_piece`); with it no stretch is placed by chance (a 50 bp stretch at its 4-5 edit
    budget: < 1e-12 in any contig), while (1) keeps a gap of any length. A spacer whose two ends both lie inside
    material and inside W (two replacements around it) is anchored at no end and is not searched."""
    if fetch is None or not material:
        return []
    key = (material.upper(), contig, a_last, b_first, id_a, id_b, getattr(block_is_repeat, "__func__", block_is_repeat),
           id(getattr(block_is_repeat, "__self__", block_is_repeat)))
    cache = _cache_for(fetch)
    if cache is not None and key in cache:
        return list(cache[key])
    ident = min([x for x in (id_a, id_b) if x] or [0.99])
    merged: list = []
    for p in _in_place(key[0], contig, a_last, b_first, id_a, id_b, ident, fetch, block_is_repeat):
        if merged and merged[-1][1] == p[0] and merged[-1][3] + 1 == p[2]:
            merged[-1] = (merged[-1][0], p[1], merged[-1][2], p[3])
        else:
            merged.append(p)
    if cache is not None:
        if len(cache) >= 4096:
            cache.clear()
        cache[key] = tuple(merged)
    return merged


_PIECE_CACHES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _cache_for(fetch) -> Optional[dict]:
    """The pieces already read with this reference accessor (the read-level junction asks every alignment of a read
    at every junction near it), held only as long as the accessor's owner lives (a RefIndex pins its mappy indexes)."""
    owner = getattr(fetch, "__self__", fetch)
    try:
        d = _PIECE_CACHES.get(owner)
        if d is None:
            d = _PIECE_CACHES[owner] = {}
        return d
    except TypeError:
        return None


def _in_place(m: str, contig: str, a_last: int, b_first: int, id_a, id_b, ident: float, fetch: BlockSeq,
              block_is_repeat) -> list:
    n = len(m)
    if not n:
        return []
    own = continuation_owner(m, contig, a_last, b_first, id_a, id_b, fetch)
    if own is not None:
        side, used = own
        return [(0, n, b_first - used, b_first - 1)] if side == "B" else [(0, n, a_last + 1, a_last + used)]
    sp = _spacer(m, contig, a_last, b_first, ident, fetch, block_is_repeat)
    if sp is None:
        return []
    q0, q1, rf, rl = sp
    left = _in_place(m[:q0], contig, a_last, rf, id_a, ident, ident, fetch, block_is_repeat)
    right = [(q1 + x0, q1 + x1, r0, r1) for x0, x1, r0, r1 in
             _in_place(m[q1:], contig, rl, b_first, ident, id_b, ident, fetch, block_is_repeat)]
    return left + [sp] + right


_SCORE_OP = re.compile(r"(\d+)([=XID])")
# the bases one edit can cost `_grow`'s score peak: a single-base gap (6 + 2) outweighs the matches after it until 8
# more follow, and the edit's own base (a mismatch, 4, less)
_PEAK_LOSS = 9


def _grow(x: str, y: str) -> tuple[int, int, int]:
    """x[:i] against y[:j], both anchored at their first base: the (i, j, edits) where map-hifi's own scoring of the
    alignment (+1 match, -4 mismatch, gaps min(6 + 2l, 26 + l)) peaks along the path."""
    import edlib
    if not x or not y:
        return 0, 0, 0
    res = edlib.align(x, y, mode="SHW", task="path")
    sc = i = j = ed = 0
    best = (0, 0, 0, 0)
    for k, op in _SCORE_OP.findall(res.get("cigar") or ""):
        k = int(k)
        if op == "=":
            sc += k; i += k; j += k
        elif op == "X":
            sc -= 4 * k; i += k; j += k; ed += k
        else:
            sc -= min(6 + 2 * k, 26 + k); ed += k
            if op == "I":
                i += k
            else:
                j += k
        if sc > best[0]:
            best = (sc, i, j, ed)
    return best[1], best[2], best[3]


def _snap_end(m: str, W: str, q0: int, q1: int, w0: int, w1: int, k: int) -> tuple[int, int]:
    """The far end (q1, w1) of m[q0:q1] ~ W[w0:w1] carried to the end of the material and / or of W when within `k`
    bases of it: the score peak of `_grow` stops before a read error in the last bases of a spacer, and a spacer
    whose true end IS a boundary (the material's end: the next segment; W's end: the right block) would lose them."""
    import edlib
    n, d = len(m), len(W)
    nq, nw = n - q1 <= k, d - w1 <= k
    if nq and nw:
        return n, d
    def end_of(x: str, y: str) -> Optional[int]:      # x whole against a prefix of y: the prefix length, of
        res = edlib.align(x, y, mode="SHW", task="locations")   # equal-scoring ends the one nearest len(x)
        if res["editDistance"] < 0 or not res["locations"]:
            return None
        return min((e + 1 for _s, e in res["locations"]), key=lambda t: abs(t - len(x)))
    if nq:
        t = end_of(m[q0:n], W[w0:w0 + (n - q0) + k])
        return (n, w0 + t) if t is not None else (q1, w1)
    if nw:
        t = end_of(W[w0:d], m[q0:q0 + (d - w0) + k])
        return (q0 + t, d) if t is not None else (q1, w1)
    return q1, w1


def _second_placement(s: str, contig: str, fetch: BlockSeq, own0: int, own1: int, k: int,
                      chunk: int = 4_000_000) -> bool:
    """Does `s` align within `k` edits anywhere on the contig outside its own placement [own0, own1) (0-based)?
    The contig is scanned in chunks (no whole-chromosome copy), the own placement masked."""
    import edlib
    L, pos = len(s), 0
    while True:
        t = (fetch(contig, pos, pos + chunk + L + k) or "").upper()
        if len(t) < L - k:
            return False
        a, b = max(own0 - pos, 0), min(own1 - pos, len(t))
        if b > a:
            t = t[:a] + "N" * (b - a) + t[b:]
        if edlib.align(s, t, mode="HW", task="distance", k=k)["editDistance"] >= 0:
            return True
        if len(t) < chunk + L + k:
            return False
        pos += chunk


def _spacer(m: str, contig: str, a_last: int, b_first: int, ident: float, fetch: BlockSeq,
            block_is_repeat) -> Optional[tuple[int, int, int, int]]:
    """The longest in-place stretch of material `m` found from one of its four anchoring ends (`in_place_pieces`)."""
    import edlib
    from .bridge import error_budget
    n, d, P = len(m), b_first - a_last - 1, REP_MIN
    if n < P or d < P:
        return None
    W = (fetch(contig, a_last, b_first - 1) or "").upper()
    if len(W) != d:
        return None
    budget = lambda L: int(error_budget(L, ident, reads=1))
    kP = budget(P)

    def place(probe: str, text: str):
        res = edlib.align(probe, text, mode="HW", task="locations", k=kP)
        if res["editDistance"] < 0 or not res["locations"]:
            return None
        starts = [st for st, _ in res["locations"]]
        return None if max(starts) - min(starts) > kP else res["locations"][0]     # two placements tie: none

    rev = lambda c: (n - c[1], n - c[0], d - c[3], d - c[2])          # a stretch of the reversed pair, forward
    cands = []                                         # (q0, q1, w0, w1): m[q0:q1] ~ W[w0:w1], snapped and as grown
    mr, Wr = m[::-1], W[::-1]
    loc = place(m[:P], W)
    if loc:                                            # the material's start, grown rightwards
        i, j, _e = _grow(m, W[loc[0]:loc[0] + n + budget(n) + 1])
        q1, w1 = _snap_end(m, W, 0, i, loc[0], loc[0] + j, _PEAK_LOSS * (kP + 1))
        cands += [(0, q1, loc[0], w1), (0, i, loc[0], loc[0] + j)]
    loc = place(mr[:P], Wr)
    if loc:                                            # the material's end, grown leftwards
        i, j, _e = _grow(mr, Wr[loc[0]:loc[0] + n + budget(n) + 1])
        q1, w1 = _snap_end(mr, Wr, 0, i, loc[0], loc[0] + j, _PEAK_LOSS * (kP + 1))
        cands += [rev((0, q1, loc[0], w1)), rev((0, i, loc[0], loc[0] + j))]
    loc = place(W[:P], m)
    if loc:                                            # W's start, grown rightwards
        i, j, _e = _grow(W[:n + budget(n) + 1], m[loc[0]:])
        w1, q1 = _snap_end(W, m, 0, i, loc[0], loc[0] + j, _PEAK_LOSS * (kP + 1))
        cands += [(loc[0], q1, 0, w1), (loc[0], loc[0] + j, 0, i)]
    loc = place(Wr[:P], mr)
    if loc:                                            # W's end, grown leftwards
        i, j, _e = _grow(Wr[:n + budget(n) + 1], mr[loc[0]:])
        w1, q1 = _snap_end(Wr, mr, 0, i, loc[0], loc[0] + j, _PEAK_LOSS * (kP + 1))
        cands += [rev((loc[0], q1, 0, w1)), rev((loc[0], loc[0] + j, 0, i))]
    k = _PEAK_LOSS * (kP + 1)
    tried = []
    for c in cands:                                    # an anchored end placed a base or two off a boundary by a read
        snapped = (0 if c[0] <= k else c[0], c[1], 0 if c[2] <= k else c[2], c[3])   # error at the probe's edge
        tried += [snapped, c] if snapped != c else [c]
    for q0, q1, w0, w1 in sorted(dict.fromkeys(tried), key=lambda c: -(c[1] - c[0])):
        L = q1 - q0
        if L < P or w1 - w0 < P:
            continue
        e = edlib.align(m[q0:q1], W[w0:w1], mode="NW", task="distance", k=budget(L))["editDistance"]
        if e < 0 or by_chance(L, e, 2 * (n + d)):
            continue
        if _second_placement(m[q0:q1], contig, fetch, a_last + w0, a_last + w1, budget(L)):
            continue                                   # a copy elsewhere: the stretch names no position
        if block_is_repeat is not None and block_is_repeat(contig, a_last + w0, a_last + w1):
            continue
        return q0, q1, a_last + w0 + 1, a_last + w1
    return None


def junction_sa_segments(aln: pysam.AlignedSegment, min_mapq: int = 20, sa_min_identity: Optional[float] = None) -> list:
    """[(SA index, 0-based reference start, CIGAR, segment identity)] of the read's SA segments on this alignment's
    contig and strand that may define a junction: placed at MAPQ >= min_mapq and not aligned below the analysis
    identity (module docstring). The repeat-copy rule (`block_is_repeat`) is the caller's, since it needs the
    reference index. One selection for the split signals and the read-level junction (haplotype.in_place_junction)."""
    if not aln.has_tag("SA"):
        return []
    sa = aln.get_tag("SA")
    ids = _sa_identities(sa)
    ev_ids = _sa_evidence_identities(aln, sa, ids) if sa_min_identity is not None else ids   # the bar's value; `ids` stays the segment's observed identity
    strand = "-" if aln.is_reverse else "+"
    out = []
    for k, (rname, spos, sstrand, scigar, smapq) in enumerate(_parse_sa(sa)):
        if rname != aln.reference_name or sstrand != strand or smapq < min_mapq:
            continue
        if not identity_ok(ev_ids[k], sa_min_identity):
            continue
        out.append((k, spos, scigar, ids[k]))
    return out


def _cigar_str_spans(cigar: str) -> tuple[int, int, int, int]:
    """For a CIGAR string return (left_clip, ref_len, query_aligned_len, right_clip)."""
    ops = _CIGAR_RE.findall(cigar)
    left = right = ref = qry = 0
    for i, (n, op) in enumerate(ops):
        n = int(n)
        if op in "SH":
            if i == 0:
                left = n
            else:
                right = n
        else:
            if op in "MDN=X":
                ref += n
            if op in "MI=X":
                qry += n
    return left, ref, qry, right


def _ref_advance(cigar: str, qbases: int) -> int:
    """Reference bases covered by the first `qbases` aligned query bases of a CIGAR string (leading clips skipped).
    Used to trim a split segment whose first query bases were already aligned by the other segment."""
    ref = 0
    for n, op in _CIGAR_RE.findall(cigar):
        n = int(n)
        if op in "SH" or qbases <= 0:
            continue
        if op in "MI=X":
            if n >= qbases:
                return ref + (qbases if op != "I" else 0)
            qbases -= n
        if op in "MDN=X":
            ref += n
    return ref


def _edit_distance(aln: pysam.AlignedSegment) -> Optional[int]:
    """The alignment's edit distance: the NM tag, or, when the tag is absent and the CIGAR spells
    matches as =/X (no M op), the NM definition recomputed from the CIGAR alone (X + inserted +
    deleted bases, exactly what samtools calmd would write). An M-form CIGAR without NM hides its
    mismatches and yields None."""
    if aln.has_tag("NM"):
        return aln.get_tag("NM")
    nm = 0
    has_eqx = False
    for op, n in aln.cigartuples or []:
        if op == _M:
            return None
        if op in (_EQ, _X):
            has_eqx = True
            if op == _X:
                nm += n
        elif op in (_I, _D):
            nm += n
    return nm if has_eqx else None


def read_identity(aln: pysam.AlignedSegment, gap_min: int = 50) -> Optional[float]:
    """Identity of one alignment = (aligned columns - mismatches - small indel bases) / aligned columns.

    I/D operations >= gap_min bp (the InDel events themselves) are excluded from both numerator and
    denominator, so a read carrying a real 10 kb deletion still scores ~1.0 while a read from a
    near strain scores ~0.97. Needs the NM tag (mismatches + inserted + deleted bases), or an =/X
    CIGAR to derive it from; returns None without either.
    """
    nm = _edit_distance(aln)
    if nm is None:
        return None
    letter = {_M: "M", _EQ: "=", _X: "X", _I: "I", _D: "D"}
    idt = _identity_of_ops(nm, ((letter.get(op, ""), n) for op, n in aln.cigartuples or []), gap_min)
    return None if idt is None else round(idt, 5)


def check_identity_evidence(bam: str, contigs: Optional[list[str]] = None, sample: int = 1000) -> tuple[int, int]:
    """Preflight for a BAM's identity evidence: of the first `sample` mapped records - restricted to
    `contigs` when given, because a shared multi-contig BAM may be tagged differently from the contig
    under analysis - how many have no computable edit distance (no NM tag AND an M-form CIGAR)?
    Returns (sampled, missing). missing == sampled means every identity filter downstream would
    silently pass."""
    seen = missing = 0
    with pysam.AlignmentFile(bam) as fh:
        def records():
            if contigs:
                for c in contigs:
                    yield from fh.fetch(c)
            else:
                yield from fh
        for aln in records():
            if aln.is_unmapped:
                continue
            seen += 1
            if _edit_distance(aln) is None:
                missing += 1
            if seen >= sample:
                break
    return seen, missing


def check_quality_evidence(bam: str, contigs: Optional[list[str]] = None, sample: int = 1000) -> tuple[int, int]:
    """Preflight for the error credit (platform profile `error_credit`): of the first `sample` mapped records, how many
    carry no base qualities (a BAM mapped from FASTA reads)? Returns (sampled, missing). A BAM like that gives the
    credit nothing to read, so every relatedness bar would silently stay at the observed identity."""
    seen = missing = 0
    with pysam.AlignmentFile(bam) as fh:
        def records():
            if contigs:
                for c in contigs:
                    yield from fh.fetch(c)
            else:
                yield from fh
        for aln in records():
            if aln.is_unmapped:
                continue
            seen += 1
            if aln.query_qualities is None:
                missing += 1
            if seen >= sample:
                break
    return seen, missing


def check_md_evidence(bam: str, contigs: Optional[list[str]] = None, sample: int = 1000) -> tuple[int, int]:
    """Preflight for the confident-base identity (platform profile `confident_q`): of the first `sample` mapped records,
    how many hide their mismatches (an M-form CIGAR without an MD tag; `has_mismatch_evidence`)? Returns (sampled,
    missing)."""
    seen = missing = 0
    with pysam.AlignmentFile(bam) as fh:
        def records():
            if contigs:
                for c in contigs:
                    yield from fh.fetch(c)
            else:
                yield from fh
        for aln in records():
            if aln.is_unmapped:
                continue
            seen += 1
            if not has_mismatch_evidence(aln):
                missing += 1
            if seen >= sample:
                break
    return seen, missing


def load_sa_identities(bam: str, contigs: Optional[list[str]] = None) -> int:
    """Load the `saidentity` table of ``bam`` for a stage that evaluates SA entries (signals, big-events, refine); a
    no-op returning 0 on a platform without `confident_q` (hifi: the table is never built). Call before forking workers."""
    if not platform.active().confident_q:
        return 0
    return saidentity.load(bam, contigs)


def require_quality_evidence(bam: str, contigs: Optional[list[str]] = None, who: str = "finddel") -> None:
    """Exit with a clear message when the active platform needs base qualities (`error_credit`) and sampled records of
    ``bam`` have none, or needs the mismatch positions (`confident_q`: the MD tag) and sampled records lack them.
    No-op on a platform with neither."""
    prof = platform.active()
    if not prof.error_credit and not prof.confident_q:
        return
    seen, missing = check_quality_evidence(bam, contigs)
    if missing:
        raise SystemExit(f"{who}: platform {prof.name!r} reads each alignment's identity together with the "
                         f"read's own predicted error (base qualities), but {missing}/{seen} sampled records of {bam} "
                         "have no base qualities (reads mapped from FASTA?). Map FASTQ reads with 'finddel map' "
                         "(it keeps the qualities); fasta input is refused.")
    if prof.confident_q:
        seen, missing = check_md_evidence(bam, contigs)
        if missing:
            raise SystemExit(f"{who}: platform {prof.name!r} counts each alignment's identity over its confident bases "
                             f"(Phred >= {prof.confident_q}), which needs the mismatch positions, but {missing}/{seen} sampled "
                             f"records of {bam} have no MD tag. 'finddel map' writes it (minimap2 --MD); "
                             "'samtools calmd -b in.bam ref.fa > out.bam' adds it to a BAM mapped without.")


def primary_elsewhere(aln: pysam.AlignedSegment) -> bool:
    """A supplementary alignment whose read's PRIMARY lies on another contig (the SA tag of a supplementary lists
    the primary first, as minimap2 writes it)."""
    if not aln.is_supplementary or not aln.has_tag("SA"):
        return False
    first = aln.get_tag("SA").split(";", 1)[0].split(",", 1)[0]
    return bool(first) and first != aln.reference_name


def primary_in_repeat(aln: pysam.AlignedSegment, block_is_repeat: Optional[BlockTest]) -> bool:
    """A supplementary alignment whose read's PRIMARY segment, on the same contig, lies entirely inside a repeat copy
    (``block_is_repeat``): the primary yields nothing (module docstring, a read whose blocks are all repeat copies)
    and this segment is the read's anchor, so it counts like a primary (grid v4 seed 6 REP 1111123: two split reads
    whose 2.3-3.1 kb left segment is one of six identical copies of a native repeat of the RHZ contig and whose
    right segment is uniquely placed yielded no signal at all, 2026-09-23)."""
    if block_is_repeat is None or not aln.is_supplementary or not aln.has_tag("SA"):
        return False
    sa = _parse_sa(aln.get_tag("SA"))
    if not sa:
        return False
    rname, spos, _strand, scigar, _mq = sa[0]        # minimap2 lists the primary first
    if rname != aln.reference_name:
        return False
    _l, s_ref, _q, _r = _cigar_str_spans(scigar)
    return s_ref > 0 and block_is_repeat(rname, spos, spos + s_ref)


def alignment_ok(aln: pysam.AlignedSegment, min_identity: float = 0.995, min_mapq: int = 20,
                 use_supplementary: bool = True, block_is_repeat: Optional[BlockTest] = None) -> bool:
    """Is this alignment evidence for its contig? The evidence rule, stated once for every reader of a BAM (signals,
    spanning depth, AF, xcontig): a PRIMARY alignment with MAPQ >= min_mapq and identity >= min_identity (the ANALYSIS
    cutoff, default 0.995; the BAM itself is filtered at the looser MAPPING cutoff, default 0.98, by finddel map), or a
    SUPPLEMENTARY one under the rules below. Unmapped never. A SECONDARY never (shuai, 2026-11-04: Finddel maps all
    reads to one genome and records no secondaries; one that sits in a BAM anyway, a legacy BAM or an
    `--extra --secondary=yes`, is the same read placed in another copy of a repeat and would fake indels between the
    copies, DESIGN.md "One-genome non-competitive mapping, no secondary alignments").
    A supplementary record is used through the SA tag of its primary when that primary is on the same contig; when
    the primary is on ANOTHER contig (`primary_elsewhere`) the supplementary is this contig's only record of the read
    and counts like a primary, at its own MAPQ (round 14, DESIGN.md 2026-09-22 4_C: a read of unique 4_C flank + IS
    whose primary sits on the IS contig and whose MAPQ 60 supplementary ends at the flank with the IS as its clip
    yielded no signal on 4_C at all)."""
    if aln.is_unmapped or aln.is_secondary:
        return False
    if aln.is_supplementary:
        if not use_supplementary or aln.mapping_quality < min_mapq or not (primary_elsewhere(aln) or primary_in_repeat(aln, block_is_repeat)):
            return False
    elif aln.mapping_quality < min_mapq:
        return False
    return identity_ok(evidence_identity(aln, read_identity(aln)), min_identity)


def junction_is_read(quals, q: int, w: int = REP_MIN, hard_left: bool = False, hard_right: bool = False) -> bool:
    """Is the junction between stored bases q - 1 and q of a record READ on both sides (DESIGN "A junction needs read
    flanks")? `quals` = the record's `query_qualities` (stored-sequence frame: soft clips in, hard clips out), `q` the
    0-based index of the first base after the junction. A side is the up to `w` stored bases before / from `q`; it is
    READ when MORE than half of its bases are confident (Phred >= platform `confident_q`). A side with no stored base is
    unread, except where its bases are HARD-clipped (`hard_left` / `hard_right`: the record's leading / trailing clip is
    hard; the side lies outside the record and cannot be judged from it): it is not asked. True without looking at
    `quals` when `confident_q` is 0 (hifi) or `quals` is None."""
    t = platform.active().confident_q
    if not t or quals is None:
        return True
    n = len(quals)
    for lo, hi in ((q - w, q), (q, q + w)):
        a, b = max(lo, 0), min(hi, n)
        if b <= a:
            if (lo < 0 and hard_left) or (hi > n and hard_right):
                continue
            return False
        conf = sum(1 for x in quals[a:b] if x >= t)
        if 2 * conf <= b - a:
            return False
    return True


def alignment_junction_is_read(aln: pysam.AlignedSegment, q: int, w: int = REP_MIN) -> bool:
    """`junction_is_read` for a junction at index `q` of `aln.query_sequence` (stored frame); the hard clips of the
    record's CIGAR tell which outside sides are not asked. Reads no quality when `confident_q` is 0."""
    if not platform.active().confident_q:
        return True
    ct = aln.cigartuples or []
    return junction_is_read(aln.query_qualities, q, w, bool(ct) and ct[0][0] == _H, bool(ct) and ct[-1][0] == _H)


def signals_from_read(aln: pysam.AlignedSegment, min_size: int = 50, min_clip: int = 200,
                      min_aligned: int = 500, min_aligned_frac: float = 0.0, min_mapq: int = 20,
                      block_is_repeat: Optional[BlockTest] = None, block_seq: Optional[BlockSeq] = None,
                      sa_min_identity: Optional[float] = None) -> Iterator[Signal]:
    """Yield signals from one alignment (a primary, or a supplementary under alignment_ok's rule; filtering by identity/MAPQ of
    the alignment itself is done by the caller through alignment_ok()). ``min_mapq`` applies to the SA segments: a
    supplementary segment placed with MAPQ < min_mapq defines no junction and does not explain the clip it covers
    (module docstring); ``block_is_repeat`` (contig, start, end) -> bool applies the same treatment to a same-contig
    supplementary segment whose placed block has another copy on the contig; ``sa_min_identity`` likewise to a
    segment whose own identity (1 - NM / aligned bases, `_sa_identities`) is below the analysis identity.

    Alignments whose aligned query length is below ``min_aligned`` bp or below
    ``min_aligned_frac`` of the read are skipped: in metagenomes short conserved
    elements attract reads from other organisms, giving ~150 bp alignments flanked
    by kb-long clips that look like insertion evidence but are not.
    """
    if aln.is_unmapped or (aln.is_supplementary and not (primary_elsewhere(aln) or primary_in_repeat(aln, block_is_repeat))):
        return
    qal = aln.query_alignment_length
    rl = aln.infer_read_length() or qal
    # Spurious ~150 bp hits on conserved elements are removed by min_aligned (1 kb). The additional
    # aligned-fraction rule is off by default (min_aligned_frac=0): on the RHZ truth set it discarded a read with a
    # 1,090 bp anchor and a 7,938 bp novel tail (the longest tail of the 936 kb insertion) and a read with a 576 bp
    # anchor carrying a 6,850 bp novel sequence.
    if qal < min_aligned or (min_aligned_frac > 0 and qal < min_aligned_frac * rl and qal < 2 * min_aligned):
        return
    contig = aln.reference_name
    strand = "-" if aln.is_reverse else "+"
    rid = aln.query_name
    mapq = aln.mapping_quality
    ref = aln.reference_start
    qry = 0
    cig = aln.cigartuples or []
    seq = aln.query_sequence  # includes soft-clipped bases
    idt = read_identity(aln)
    # a junction needs read flanks (junction_is_read): the qualities are looked at only with `confident_q` (never on hifi)
    quals = aln.query_qualities if platform.active().confident_q else None
    if quals is not None and seq is not None and len(quals) != len(seq):
        quals = None
    covered = _sa_query_intervals(aln, min_mapq, block_is_repeat, sa_min_identity)

    def conf_of(a: int, b: int) -> Optional[str]:
        """`clip_conf` of the stored-sequence slice [a, b): the unconfident intervals, None without qualities."""
        if quals is None:
            return None
        return encode_unconfident(np.asarray(quals[a:b]) >= platform.active().confident_q)
    read_len = aln.infer_read_length() or 0
    if block_is_repeat is not None and _needs_repeat_strip(aln, cig, min_clip, min_size):
        stripped = _strip_repeat_ends(cig, ref, contig, block_is_repeat, min_size)
        if stripped is None:
            return                  # every block of the read lies inside a repeat copy: no anchor, no signal
        cig, ref, gone = stripped
        if gone:
            if sum(n for op, n in cig if op in (_M, _EQ, _X, _I)) < min_aligned:
                return              # what is left anchored in unique sequence is below the min_aligned rule
            idt = _identity_without(aln, gone, block_seq, min_size)
    cigstr = "".join(f"{n}{_OP_CHAR[op]}" for op, n in cig)
    p_rs = ref
    p_re = ref + sum(n for op, n in cig if op in _CONSUME_REF)
    # the read's split chain: this alignment and every same-contig same-strand SA segment that defines a junction
    # (MAPQ, repeat-copy and identity rules), in read order. A junction is between two segments ADJACENT on the read,
    # so the chain's consecutive pairs are the read's junctions, whichever segment the aligner made primary (M118: the
    # primary was paired with every SA entry, and a read of three segments wrote a junction primary -> third that no
    # two adjacent read bases support, never the second -> third one). Read bases between two consecutive segments
    # that are the reference in place between them (`in_place_pieces`: one segment's continuation, or a spacer left
    # between two events of the molecule) are no clip: the gap is read, its pieces are segments of the chain and the
    # material between them the inserts of the chain's own signals
    chain: list = []
    if aln.has_tag("SA"):
        c_left, _c_ref, c_qry, _ = _cigar_str_spans(cigstr)
        chain = _split_chain((c_left, c_left + c_qry, p_rs, p_re, cigstr, idt, mapq), aln, contig, min_mapq,
                             block_is_repeat, sa_min_identity)
    pieces = _chain_pieces(seq, cig, chain, contig, block_seq, block_is_repeat)
    covered = covered + [g for _p, g in pieces.values()]
    # clips: a leading / trailing run of clip ops (H then S, or one of them); the novel part is the end adjacent to
    # the alignment, and its sequence is available when it lies within the soft part
    n_lead = 0
    while n_lead < len(cig) and cig[n_lead][0] in (_S, _H):
        n_lead += 1
    n_trail = 0
    while n_trail < len(cig) - n_lead and cig[len(cig) - 1 - n_trail][0] in (_S, _H):
        n_trail += 1
    lead_ops, trail_ops = cig[:n_lead], cig[len(cig) - n_trail:] if n_trail else []
    lead_total = sum(n for _, n in lead_ops); lead_soft = sum(n for op, n in lead_ops if op == _S)
    lead_hard = lead_total - lead_soft
    trail_hard = sum(n for op, n in trail_ops if op == _H)
    # `read_at(q)`: is the junction before index q (the chain's frame, hard clips counted; for this alignment's own
    # coordinates `qry` is the stored frame already, pass q + lead_hard) read on both sides (junction_is_read)? Every
    # signal below is yielded only when its junctions are read: ONE test per signal family, at its yield
    def read_at(q: int) -> bool:
        return quals is None or junction_is_read(quals, q - lead_hard, hard_left=lead_hard > 0, hard_right=trail_hard > 0)

    def p_f_q(p_left: int, p_qry: int, end: str) -> int:
        """This alignment's query index (stored orientation, hard clips counted) of its END / START end."""
        return p_left + p_qry if end == "END" else p_left
    if lead_total:
        novel = _novel_clip(0, lead_total, covered)
        if novel >= min_clip and read_at(lead_hard + lead_soft):
            cs = seq[lead_soft - novel:lead_soft] if (seq and novel <= lead_soft) else None
            cc = conf_of(lead_soft - novel, lead_soft) if cs is not None else None
            yield Signal(contig, p_rs + 1, CLIP_L, novel, rid, strand, mapq, clip_seq=cs, identity=idt, clip_conf=cc)  # first aligned base

    skip = set()  # cigar indices already consumed by a CIGAR_REP
    for i, (op, n) in enumerate(cig):
        if i in skip:
            if op in _CONSUME_REF:
                ref += n
            if op in _CONSUME_QRY:
                qry += n
            continue
        if op in (_S, _H):
            pass                    # clips are handled outside the loop (above and below)
        elif op in (_D, _I) and n >= REP_MIN:
            # look ahead for the partner operation of a replacement: D then I or I then D, <= 50 bp of M between
            j = i + 1
            if j < len(cig) and cig[j][0] in (_M, _EQ, _X) and cig[j][1] <= 50:
                j += 1
            partner = cig[j] if j < len(cig) else None
            other = _I if op == _D else _D
            if partner and partner[0] == other and partner[1] >= REP_MIN and max(n, partner[1]) >= min_size:
                d = n if op == _D else partner[1]
                ins_n = partner[1] if op == _D else n
                # inserted sequence: query bases of the I operation
                q_ins = qry if op == _I else qry + (cig[i + 1][1] if j == i + 2 else 0)
                ins_seq = seq[q_ins:q_ins + ins_n] if seq else None
                q_right = qry + sum(m for o, m in cig[i:j + 1] if o in _CONSUME_QRY)   # read index after the D / M / I run
                jseq = seq[max(0, qry - JUNCTION_FLANK):q_right + JUNCTION_FLANK] if seq else None
                if read_at(lead_hard + qry) and read_at(lead_hard + q_right):   # an unread run is no signal, nor its parts
                    cc = conf_of(q_ins, q_ins + ins_n) if ins_seq else None
                    yield Signal(contig, ref + 1, CIGAR_REP, d, rid, strand, mapq, end=ref + d, clip_seq=ins_seq,
                                 identity=idt, ins_size=ins_n, junction_seq=jseq, clip_conf=cc)
                skip.update(range(i + 1, j + 1))
            elif op == _D and n >= min_size and read_at(lead_hard + qry):
                jseq = seq[max(0, qry - JUNCTION_FLANK):qry + JUNCTION_FLANK] if seq else None   # qry = first read base after the gap
                yield Signal(contig, ref + 1, CIGAR_DEL, n, rid, strand, mapq, end=ref + n, identity=idt, ins_size=0, junction_seq=jseq)
            elif op == _I and n >= min_size and read_at(lead_hard + qry) and read_at(lead_hard + qry + n):
                ins = seq[qry:qry + n] if seq else None
                cc = conf_of(qry, qry + n) if ins else None
                yield Signal(contig, ref, CIGAR_INS, n, rid, strand, mapq, end=ref, clip_seq=ins, identity=idt, ins_size=n, clip_conf=cc)  # base before the insertion
        if op in _CONSUME_REF:
            ref += n
        if op in _CONSUME_QRY:
            qry += n
    trail_total = sum(n for _, n in trail_ops); trail_soft = sum(n for op, n in trail_ops if op == _S)
    if trail_total:
        q_soft = qry - trail_soft                       # stored-sequence index of the first clipped base
        rq = q_soft + lead_hard                         # read index (hard clip counted), the SA intervals' frame
        novel = _novel_clip(rq, rq + trail_total, covered)
        if novel >= min_clip and read_at(lead_hard + q_soft):
            cs = seq[q_soft:q_soft + novel] if (seq and novel <= trail_soft) else None
            cc = conf_of(q_soft, q_soft + novel) if cs is not None else None
            yield Signal(contig, p_re, CLIP_R, novel, rid, strand, mapq, clip_seq=cs, identity=idt, clip_conf=cc)  # 0-based end excl = 1-based last aligned base

    # split-read evidence via SA tag (same contig, same strand only for v0).
    # Both CIGARs are stored in reference orientation, so query coordinates derived from them are directly
    # comparable regardless of strand: the segment with the smaller query start is the left one on the reference.
    if aln.has_tag("SA"):
        p_left, p_ref, p_qry, _ = _cigar_str_spans(cigstr)
        p_qs, p_qe = p_left, p_left + p_qry
        read_len = aln.infer_read_length() or (p_left + p_qry)
        sa_entries = list(enumerate(_parse_sa(aln.get_tag("SA"))))
        if sa_min_identity is not None:
            ids = _sa_evidence_identities(aln, aln.get_tag("SA"), _sa_identities(aln.get_tag("SA")))
            sa_entries = [(k, e) for (k, e), i_ in zip(sa_entries, ids) if identity_ok(i_, sa_min_identity)]
        # a supplementary record processed here (primary on another contig) shares its SA list with the read's other
        # same-contig supplementaries: the pair's split signal is emitted ONCE, by the leftmost segment on the read
        same_contig = True                      # False: another record of this read writes the chain's junctions
        if aln.is_supplementary:
            own_f = p_left if strand == "+" else read_len - (p_left + p_qry)
            for _k, (rname, spos, sstrand, scigar, smapq) in sa_entries:
                if rname == contig and smapq >= min_mapq:
                    s_left, s_ref, s_qry, _ = _cigar_str_spans(scigar)
                    if (s_left if sstrand == "+" else read_len - (s_left + s_qry)) < own_f:
                        sa_entries = [(k, e) for k, e in sa_entries if e[0] != contig]
                        same_contig = False
                        break
        for k, (rname, spos, sstrand, scigar, smapq) in sa_entries:
            if smapq < min_mapq:
                continue    # arbitrary placement: no junction coordinate, no cross-contig clue (the clip stays, above)
            if rname != contig:
                # cross-contig continuation: which end of the primary faces the SA segment (forward-read coordinates)?
                s_left, s_ref, s_qry, _ = _cigar_str_spans(scigar)
                p_f = (p_left, p_left + p_qry) if strand == "+" else (read_len - (p_left + p_qry), read_len - p_left)
                s_f = (s_left, s_left + s_qry) if sstrand == "+" else (read_len - (s_left + s_qry), read_len - s_left)
                sa_after = s_f[0] >= p_f[0]
                qgap = (s_f[0] - p_f[1]) if sa_after else (p_f[0] - s_f[1])
                if abs(qgap) > 50:
                    continue
                junction = ("END" if strand == "+" else "START") if sa_after else ("START" if strand == "+" else "END")
                P = p_re if junction == "END" else p_rs + 1   # last aligned / first aligned base, 1-based
                if not read_at(p_f_q(p_left, p_qry, junction)):
                    continue
                yield Signal(contig, P, SPLIT_XCTG, 0, rid, strand, min(mapq, smapq), end=None, identity=idt,
                             ins_size=max(qgap, 0), partner=f"{rname}:{spos + 1}:{sstrand}:{junction}")
                continue
            s_left, s_ref, s_qry, _ = _cigar_str_spans(scigar)
            if block_is_repeat is not None and block_is_repeat(contig, spos, spos + s_ref):
                continue    # the placed block has another copy on the contig: no junction coordinate, the clip stays (module docstring)
            if sstrand != strand:
                # opposite strand on the same contig: candidate inversion junction (pure inversions only).
                # Work in forward-read coordinates so the two segments can be ordered along the read.
                p_f = (p_left, p_left + p_qry) if strand == "+" else (read_len - (p_left + p_qry), read_len - p_left)
                s_f = (s_left, s_left + s_qry) if sstrand == "+" else (read_len - (s_left + s_qry), read_len - s_left)
                sa_after = s_f[0] >= p_f[0]
                qgap = (s_f[0] - p_f[1]) if sa_after else (p_f[0] - s_f[1])
                if abs(qgap) > 50:
                    continue  # novel or duplicated sequence at the junction: not a pure inversion
                # which reference end of each segment faces the junction
                p_end = ("END" if strand == "+" else "START") if sa_after else ("START" if strand == "+" else "END")
                s_end = ("START" if sstrand == "+" else "END") if sa_after else ("END" if sstrand == "+" else "START")
                if p_end != s_end:
                    continue  # END-START joins are same-strand-like events, not inversion junctions
                s_rs, s_re = spos, spos + s_ref
                p_c = p_re if p_end == "END" else p_rs
                s_c = s_re if s_end == "END" else s_rs
                a_pos, b_pos = min(p_c, s_c), max(p_c, s_c)      # 0-based half-open [a_pos, b_pos) inverted
                if b_pos - a_pos < min_size:
                    continue
                if not read_at(p_f_q(p_left, p_qry, p_end)):
                    continue
                kind = SPLIT_INV_A if p_end == "END" else SPLIT_INV_B
                yield Signal(contig, a_pos + 1, kind, b_pos - a_pos, rid, strand, min(mapq, smapq), end=b_pos, identity=idt, ins_size=0)
                continue
            # same contig, same strand: a segment of the chain, paired with its neighbours below
        if same_contig:
            segs = _expand_chain(chain, pieces)                             # the gaps read: host pieces in place between
            for sa_, sb_ in zip(segs, segs[1:]):
                if not (read_at(sa_[1]) and read_at(sb_[0])):
                    continue
                yield from _pair_signals(sa_[:5], sb_[:5], seq, cig, contig, rid, strand, min(sa_[6], sb_[6]), idt, min_size)


def _split_chain(own: tuple, aln: pysam.AlignedSegment, contig: str, min_mapq: int,
                 block_is_repeat: Optional[BlockTest], sa_min_identity: Optional[float]) -> list:
    """The read's split chain on this contig and strand: `own` = this alignment's segment (query start, query end,
    reference start 0-based, reference end exclusive, CIGAR, identity, MAPQ; query in stored-sequence coordinates,
    hard clips counted as `_cigar_str_spans` does) and every SA segment that defines a junction
    (`junction_sa_segments`: same contig and strand, MAPQ >= min_mapq, not below the analysis identity; then the
    repeat-copy rule), sorted by query start = read order on either strand (stored CIGARs are in reference
    orientation, so the segment with the smaller query start is the left one on the reference). A segment whose read
    bases another segment of the chain already aligns is no segment the read passes through: it defines no junction
    (as before, for two segments) and does not break the chain of the ones that do."""
    segs = [own]
    if aln.has_tag("SA"):
        mapqs = [e[4] for e in _parse_sa(aln.get_tag("SA"))]
        for k, spos, scigar, s_id in junction_sa_segments(aln, min_mapq, sa_min_identity):
            s_left, s_ref, s_qry, _ = _cigar_str_spans(scigar)
            if block_is_repeat is not None and block_is_repeat(contig, spos, spos + s_ref):
                continue
            segs.append((s_left, s_left + s_qry, spos, spos + s_ref, scigar, s_id, mapqs[k]))
    segs.sort(key=lambda t: t[:4])
    out = []
    for i, s in enumerate(segs):
        n = s[1] - s[0]
        inside = any(j != i and o[0] <= s[0] and s[1] <= o[1] and (o[1] - o[0] > n or (o[1] - o[0] == n and j < i))
                     for j, o in enumerate(segs))
        if not inside:
            out.append(s)
    return out


def _chain_pieces(seq: Optional[str], cig: list, chain: list, contig: str, block_seq: Optional[BlockSeq],
                  block_is_repeat: Optional[BlockTest]) -> dict:
    """{index of the chain's pair (i, i + 1): (pieces, (gap start, gap end))} for the consecutive segments of the
    read's split chain separated by read bases holding reference in place between the two (`in_place_pieces`; pieces
    as (query start, query end, reference start 0-based, reference end exclusive) in read coordinates). Needs the
    reference (`block_seq`) and a stored sequence in register with the SA coordinates (no hard clip)."""
    if block_seq is None or not seq or len(chain) < 2 or any(op == _H for op, _ in cig):
        return {}
    out: dict = {}
    for i, (a, b) in enumerate(zip(chain, chain[1:])):
        gap = (a[1], b[0])
        if gap[1] <= gap[0] or gap[1] > len(seq):
            continue
        pcs = in_place_pieces(seq[gap[0]:gap[1]], contig, a[3], b[2] + 1, a[5], b[5], block_seq, block_is_repeat)
        if pcs:
            out[i] = ([(gap[0] + q0, gap[0] + q1, rf - 1, rl) for q0, q1, rf, rl in pcs], gap)
    return out


def _expand_chain(chain: list, pieces: dict) -> list:
    """The split chain with each gap's in-place pieces (`_chain_pieces`) put in as segments (`_chain_with_pieces`,
    pair by pair; a segment extended by one gap's piece keeps that extension into the next pair)."""
    if not pieces or len(chain) < 2:
        return chain
    out = [chain[0]]
    for i, b in enumerate(chain[1:]):
        if i in pieces:
            res = _chain_with_pieces(out[-1], b, pieces[i][0])
            out[-1] = res[0]
            out.extend(res[1:])
        else:
            out.append(b)
    return out


def _chain_with_pieces(a: tuple, b: tuple, pieces: list) -> list:
    """The two segments of a split pair (query start, query end, reference start 0-based, reference end exclusive,
    CIGAR, identity, MAPQ; read order) with the in-place host pieces of the gap between them (`in_place_pieces`, read
    frame): a piece adjacent to a segment on both axes extends it (its own continuation), the rest are segments of
    their own (no CIGAR or identity; the pair's MAPQ, so every sub-pair's signal carries the pair's)."""
    a, b = list(a), list(b)
    mq = min(a[6], b[6])
    mids = []
    for qs, qe, rs, re_ in pieces:
        if not mids and qs == a[1] and rs == a[3]:
            a[1], a[3] = qe, re_
        elif qe == b[0] and re_ == b[2]:
            b[0], b[2] = qs, rs
        else:
            mids.append((qs, qe, rs, re_, None, None, mq))
    return [tuple(a)] + mids + [tuple(b)]


def _pair_signals(a: tuple, b: tuple, seq: Optional[str], cig: list, contig: str, rid: str, strand: str, mapq: int,
                  idt: Optional[float], min_size: int) -> Iterator[Signal]:
    """The split signal between two consecutive same-strand segments of one read (read order; `_chain_with_pieces`)."""
    (a_qs, a_qe, a_rs, a_re, _a_cig), (b_qs, b_qe, b_rs, b_re, b_cig) = a, b
    ref_gap = b_rs - a_re
    qry_gap = b_qs - a_qe
    if ref_gap < -500:
        # the later read segment maps UPSTREAM of the earlier one: the read carries reference sequence
        # twice (tandem duplication, or a read across the origin of a circular contig). Not an insertion of
        # novel sequence; recorded as SPLIT_DUP with size = duplicated span, never as INS.
        if -ref_gap >= min_size:
            # pos = first duplicated base (1-based), end = last duplicated base: the read carries [pos, end] twice
            # partner = where the read's END-side segment begins: a tandem duplication of [pos, end] has junction
            # reads whose end-side segment starts at or before pos (they come through the whole unit); a segment
            # starting far inside the interval means only that piece was copied (2026-09-17, 94_C 894280)
            # the bases between the two segments (a junction Y -> s that carries inserted sequence: the
            # molecule reads [Y][those bases][s ..]): stored like a SPLIT_INS insert, in the read's stored
            # orientation, never under a hard clip
            dup_ins = seq[a_qe:b_qs] if (seq and qry_gap >= REP_MIN and not any(op == _H for op, _ in cig)) else None
            if dup_ins is not None and len(dup_ins) != qry_gap:
                dup_ins = None
            yield Signal(contig, b_rs + 1, SPLIT_DUP, -ref_gap, rid, strand, mapq, end=a_re, identity=idt,
                         ins_size=max(qry_gap, 0), partner=f"seg:{a_rs + 1}", clip_seq=dup_ins)
        return
    # small negative gaps = overlap (micro-homology on the reference, or duplicated query bases): shift both so
    # that the smaller one becomes 0 and the difference is preserved
    shift = min(ref_gap, qry_gap)
    d, ins_n = (ref_gap - shift, qry_gap - shift) if shift < 0 else (ref_gap, qry_gap)
    # Query overlap (both segments aligned the same read bases: a sequence present on both sides of the
    # deletion, e.g. a 97 bp near-identical copy at each end of the 9,616 bp deletion of susan 543_C): the
    # later segment is trimmed by those bases, so the deletion END moves right by the reference bases they
    # cover. Before, only the size was corrected (9616) while pos / end still spanned 9519, and
    # candidates._finish (size = end - start + 1) turned the size back into 9519, leaving a second DEL row
    # 97 bp short of the CIGAR carriers' (shuai, 2026-09-18).
    if qry_gap < 0 and -qry_gap >= b_qe - b_qs:
        return    # the later segment lies entirely inside the earlier one on the read: no junction
    end_shift = _ref_advance(b_cig, -qry_gap) if shift == qry_gap and qry_gap < 0 else 0
    if end_shift:
        d = ref_gap + end_shift
    if max(d, ins_n) < min_size:
        return
    # the inserted sequence is the read between the two aligned segments (both CIGARs are in the stored
    # orientation, so the slice is in reference orientation like a CLIP tail). Without it an exact allele
    # seen only by split reads has no representative sequence, the clipped reads of the same insertion cannot
    # be assigned to it and are bridged as a second "allele" (fp_events 485127: 12,000 + 12,001 bp).
    ins_seq = seq[a_qe + min(shift, 0):b_qs] if (seq and ins_n >= REP_MIN) else None
    if ins_seq is not None and len(ins_seq) != ins_n:
        ins_seq = None      # hard clips or an SA CIGAR the stored sequence does not cover: no sequence rather than a wrong one
    # the read's junction segment: the left segment is whole (its end a_qe is the junction, also when the
    # segments overlap on the read), the left flank of a right-hand primary lies in its soft clip. A
    # hard-clipped primary would put SA query coordinates and `seq` out of register: no sequence then.
    # The window never leaves the two segments' own aligned read bases [a_qs, b_qe): a read whose left
    # segment is a 327 bp piece followed by a MAPQ 0 segment from elsewhere (4_C 1628507, read 99420448) would
    # otherwise put 173 bases of another locus into its junction segment (88 edits against its own haplotype).
    hard = any(op == _H for op, _ in cig)
    j_lo, j_hi = max(a_qs, a_qe - JUNCTION_FLANK), min(b_qe, a_qe + JUNCTION_FLANK)
    if ins_n < REP_MIN:
        jseq = seq[j_lo:j_hi] if (seq and not hard) else None
        yield Signal(contig, a_re + 1, SPLIT_DEL, d, rid, strand, mapq, end=b_rs + end_shift, identity=idt, ins_size=0, junction_seq=jseq)
    elif d < REP_MIN:
        # A reference overlap of the two segments (shift < 0: a target-site duplication, junction homology)
        # puts the first |shift| bases of the insert BEFORE the primary's end, and the slice above takes
        # them; the position follows the slice: the insert begins at the reference base its first read
        # base is aligned to, a_re + shift. At a_re the same molecule was written |shift| bases from its
        # CIGAR reading (2678_C 279278 / 279288, an 861 bp IS with a 10 bp TSD: edit distance 0 between
        # the two readings, no rotation joins them, two records; round 18 (s)).
        p_ins = a_re + min(shift, 0)
        yield Signal(contig, p_ins, SPLIT_INS, ins_n, rid, strand, mapq, end=p_ins, identity=idt, ins_size=ins_n, clip_seq=ins_seq)
    else:
        jseq = seq[j_lo:min(b_qe, b_qs + JUNCTION_FLANK)] if (seq and not hard) else None   # REP only with shift >= 0: insert = seq[a_qe:b_qs]
        yield Signal(contig, a_re + 1, SPLIT_REP, d, rid, strand, mapq, end=b_rs, identity=idt, ins_size=ins_n, clip_seq=ins_seq,
                     junction_seq=jseq)   # a query overlap leaves no inserted bases: REP never has an end shift


def _blocks(cig: list[tuple[int, int]], ref_start: int, min_size: int) -> list[tuple[int, int, int, int, int, int]]:
    """Contiguous aligned blocks of a CIGAR: (first op index, last op index, ref start, ref end, query start, query
    end), 0-based half-open, query in stored-sequence coordinates (hard clips excluded), split at every D / I / N of
    >= min_size bp (the discontinuity rule of refine's `_contiguous_anchor`). Clips belong to no block."""
    out = []
    ref = qry = 0
    cur = None          # [first, last, r_st, q_st]
    for i, (op, n) in enumerate(cig):
        if op in (_S, _H):
            if op == _S:
                qry += n
            continue
        if op in (_D, _I, _N) and n >= min_size:
            if cur is not None:
                out.append((cur[0], cur[1], ref_start + cur[2], ref_start + ref, cur[3], qry)); cur = None
        else:
            if cur is None:
                cur = [i, i, ref, qry]
            cur[1] = i
        if op in _CONSUME_REF:
            ref += n
        if op in _CONSUME_QRY:
            qry += n
    if cur is not None:
        out.append((cur[0], cur[1], ref_start + cur[2], ref_start + ref, cur[3], qry))
    return out


def _strip_repeat_ends(cig: list[tuple[int, int]], ref_start: int, contig: str, block_is_repeat: BlockTest,
                       min_size: int) -> Optional[tuple[list[tuple[int, int]], int, list]]:
    """Strip the terminal blocks that lie inside a repeat copy (module docstring): returns (cigar, reference start,
    stripped blocks) with the stripped blocks' read bases turned into soft clip, or None when every block is a
    repeat copy. A hard clip at the stripped end is kept in front of the new soft clip. The stripped blocks
    (`_blocks` tuples) let the caller recompute the read's identity over what is left."""
    blocks = _blocks(cig, ref_start, min_size)
    if not blocks:
        return None
    # the units tested are runs of blocks separated by an insertion only: an I consumes no reference, so the block
    # beyond it is contiguous with its neighbour on the reference and placed BY that neighbour (the aligner's
    # alternative for it was a clip, not another copy), whereas a D / N is the aligner's choice of where the read
    # continues, among the copies (M27). Grid v4 seed 1 INS 974593, 300 bp inside a native 1,659 bp x 4 array of the
    # RHZ contig: split at the I, a carrier's 3.9 kb block of array before the insertion was "a copy" and the exact
    # CIGAR insertion became a 4.2 kb clip whose tail lands in the array and is silent (2026-09-23).
    units: list[list[int]] = []
    for k, b in enumerate(blocks):
        if units and not any(op in (_D, _N) and n >= min_size for op, n in cig[blocks[k - 1][1] + 1:b[0]]):
            units[-1][1] = k
        else:
            units.append([k, k])
    is_repeat = lambda u: block_is_repeat(contig, blocks[u[0]][2], blocks[u[1]][3])
    lo, hi = 0, len(units) - 1
    while lo <= hi and is_repeat(units[lo]):
        lo += 1
    if lo > hi:
        return None
    while hi > lo and is_repeat(units[hi]):
        hi -= 1
    b_lo, b_hi = units[lo][0], units[hi][1]
    first, last = blocks[b_lo], blocks[b_hi]
    # M61 (round 23, 1230_C DEL_1 / DEL_4): an INTERNAL unit lying wholly inside a repeat copy, with a D / N gap
    # on each side, is the aligner's choice among the element's copies exactly like a terminal one - two gaps
    # around an all-copy block do not place it, they are where the aligner jumped copies. The read's claim is ONE
    # junction, [unique][copy][unique]: the run of repeat units and the gaps around it become D (the interval) +
    # I (the run's read bases), which the CIGAR_REP extractor pairs into a replacement whose insert is the copy
    # the read actually carries. The rewritten blocks join `stripped` so the identity is measured on the unique
    # anchors, like a stripped terminal block's.
    mid: list[tuple[int, int]] = []
    internal: list = []
    k = lo
    prev_end = first[0]                                   # cigar index where the pending copy starts
    mid_start = first[0]
    while k <= hi:
        if lo < k <= hi and is_repeat(units[k]):
            run_lo = k
            while k < hi and is_repeat(units[k + 1]):
                k += 1
            if k == hi:                                   # the run reaches the kept end: cannot rewrite past hi
                break                                     # (hi itself is non-repeat by the walk above, so k < hi)
            a_ = blocks[units[run_lo - 1][1]][1] + 1      # first op after the left neighbour's last block
            b_ = blocks[units[k + 1][0]][0]               # first op of the right neighbour
            mid += list(cig[mid_start:a_])
            span = cig[a_:b_]
            d_n = sum(n for op, n in span if op in _CONSUME_REF)
            i_n = sum(n for op, n in span if op in _CONSUME_QRY)
            mid += ([(_D, d_n)] if d_n else []) + ([(_I, i_n)] if i_n else [])
            internal += blocks[units[run_lo][0]:units[k][1] + 1]
            mid_start = b_
        k += 1
    mid += list(cig[mid_start:last[1] + 1])
    if lo == 0 and hi == len(units) - 1 and not internal:
        return cig, ref_start, []
    head = [x for x in cig[:first[0]] if x[0] == _H]                     # a leading hard clip stays
    lead_q = sum(n for op, n in cig[:first[0]] if op in _CONSUME_QRY)    # soft clip + stripped blocks' read bases
    tail_q = sum(n for op, n in cig[last[1] + 1:] if op in _CONSUME_QRY)
    foot = [x for x in cig[last[1] + 1:] if x[0] == _H]
    out = head + ([(_S, lead_q)] if lead_q else []) + mid + ([(_S, tail_q)] if tail_q else []) + foot
    return out, first[2], blocks[:b_lo] + internal + blocks[b_hi + 1:]


def _identity_without(aln: pysam.AlignedSegment, stripped: list, block_seq: Optional[BlockSeq], gap_min: int = 50) -> Optional[float]:
    """`read_identity` of the alignment with the stripped blocks taken out of both numerator and denominator: the
    stripped block is a copy of ANOTHER locus, and its divergence from this locus (an inserted IS aligned onto a
    copy 1 % away) is the very reason it was stripped, not the read's identity to this genome. The block's
    errors are measured by edlib (NW, the block's read bases against its reference bases); without `block_seq`
    the alignment's identity is returned unchanged."""
    nm = _edit_distance(aln)
    if not stripped or block_seq is None or nm is None or aln.query_sequence is None:
        return read_identity(aln, gap_min)
    import edlib
    m = small = big = 0
    for op, n in aln.cigartuples or []:
        if op in (_M, _EQ, _X):
            m += n
        elif op in (_I, _D):
            if n >= gap_min:
                big += n
            else:
                small += n
    cols = m + small
    err = nm - big                       # mismatches + small indel bases over the whole alignment
    seq = aln.query_sequence
    for _, _, r_st, r_en, q_st, q_en in stripped:
        ref = block_seq(aln.reference_name, r_st, r_en)
        if ref is None:
            return read_identity(aln, gap_min)
        d = edlib.align(seq[q_st:q_en], ref, mode="NW", task="distance")["editDistance"]
        cols -= max(q_en - q_st, r_en - r_st)
        err -= max(d, 0)
    if cols <= 0:
        return None
    return round(max(cols - max(err, 0), 0) / cols, 4)


def _sa_query_intervals(aln: pysam.AlignedSegment, min_mapq: int = 0,
                        block_is_repeat: Optional[BlockTest] = None, sa_min_identity: Optional[float] = None) -> list[tuple[int, int]]:
    """Query intervals (stored orientation) covered by same-contig, same-strand SA segments placed with MAPQ >= min_mapq
    whose placed block is not a repeat copy (``block_is_repeat``) and whose own identity is not below
    ``sa_min_identity``. A segment below min_mapq, lying in a copy of a repeat, or aligned below the analysis
    identity explains nothing: the clipped bases it covers stay novel and reach the CLIP signal."""
    if not aln.has_tag("SA"):
        return []
    strand = "-" if aln.is_reverse else "+"
    out = []
    ids = (_sa_evidence_identities(aln, aln.get_tag("SA"), _sa_identities(aln.get_tag("SA")))
           if sa_min_identity is not None else None)
    for k, (rname, spos, sstrand, scigar, mq) in enumerate(_parse_sa(aln.get_tag("SA"))):
        if rname != aln.reference_name or sstrand != strand or mq < min_mapq:
            continue
        if ids is not None and not identity_ok(ids[k], sa_min_identity):
            continue
        s_left, s_ref, s_qry, _ = _cigar_str_spans(scigar)
        if block_is_repeat is not None and block_is_repeat(rname, spos, spos + s_ref):
            continue
        out.append((s_left, s_left + s_qry))
    return out


def _novel_clip(clip_start: int, clip_end: int, covered: list[tuple[int, int]]) -> int:
    """Clipped bases not explained by another alignment of the same read (= novel sequence)."""
    n = clip_end - clip_start
    for a, b in covered:
        n -= max(0, min(clip_end, b) - max(clip_start, a))
    return max(n, 0)


def iter_signals(bam_path: str, contig: Optional[str] = None, start: Optional[int] = None,
                 end: Optional[int] = None, min_size: int = 50, min_clip: int = 200,
                 min_mapq: int = 20, min_aligned: int = 500, min_aligned_frac: float = 0.0,
                 min_identity: float = 0.995, ref_fasta: Optional[str] = None,
                 block_is_repeat: Optional[BlockTest] = None, block_seq: Optional[BlockSeq] = None) -> Iterator[Signal]:
    """``ref_fasta`` (or a ready ``block_is_repeat``) enables the repeat-copy test of supplementary segments (module
    docstring); without either only the MAPQ rule applies."""
    if block_is_repeat is None and ref_fasta:
        from .pair import RefIndex         # here, not at module level: pair.py imports this module
        idx = RefIndex(ref_fasta)
        block_is_repeat, block_seq = idx.block_is_repeat, idx.block_seq
    with pysam.AlignmentFile(bam_path, "rb") as bam:
        it = bam.fetch(contig, start, end) if contig else bam.fetch(until_eof=True)
        for aln in it:
            if not alignment_ok(aln, min_identity=min_identity, min_mapq=min_mapq, block_is_repeat=block_is_repeat):
                continue
            yield from signals_from_read(aln, min_size=min_size, min_clip=min_clip,
                                         min_aligned=min_aligned, min_aligned_frac=min_aligned_frac, min_mapq=min_mapq,
                                         block_is_repeat=block_is_repeat, block_seq=block_seq, sa_min_identity=min_identity)


def write_signals_tsv(signals: Iterable[Signal], path: str, with_seq: bool = False,
                      min_identity: Optional[float] = None) -> int:
    """`min_identity` = the analysis identity the signals were read at (`iter_signals`), written as the column
    `analysis_identity` of every row: the stages that read the BAM again (big-events' read windows) apply the same SA
    identity rule (`junction_rules`, FP_CATALOG M122). Without it the column is not written and they apply none."""
    cols = ["contig", "pos", "end", "kind", "size", "ins_size", "read_id", "strand", "mapq", "identity", "partner"] + (["clip_seq", "junction_seq"] if with_seq else []) \
        + (["clip_conf"] if with_seq and platform.active().confident_q else [])
    tail = "" if min_identity is None else f"\t{min_identity}"
    n = 0
    with open(path, "w") as fh:
        fh.write("\t".join(cols) + ("" if min_identity is None else "\tanalysis_identity") + "\n")
        for s in signals:
            row = s.to_row()
            fh.write("\t".join("" if row.get(c) is None else str(row[c]) for c in cols) + tail + "\n")
            n += 1
    return n
