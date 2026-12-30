"""The haplotype described against the reference: what a read-reconstructed sequence IS (finddel/haplotype.py, 2026-10-05).

Principle (shuai, 2026-10-05): candidate walks come from reads, not from signal kinds; every junction needs its own
evidence. Before this module Finddel read the ALIGNER's representation of a read as the event: a jump back was a
duplication, a far split a deletion or an inversion, a block placed elsewhere a paste, an insert whose prefix matched
the left flank an array expansion, and a dozen passes then corrected each other's readings (M32 / M33 / M68 / M72 /
M74-M77 of docs/FP_CATALOG.md). Here a haplotype - the consensus of the reads crossing one junction, a bridged allele,
an extension walk - is aligned to the reference ONCE (`describe`), the ordered chain of placed reference blocks and
novel blocks it returns (`Path`) is read by ONE convention (`events_from_path`) into DEL / INS / REP / INV / DUP or a
host-derived insertion, and the same `Path` says whether the walk is anchored in the host at both ends, at one end
(a one-sided breakpoint with a known tail) or at neither (a foreign molecule: it explains its reads and is no record).

Conventions, all of them properties of the sequences and never of the alignment kind:
- a placed block is a reference block the aligner puts at one place and the reference holds once (MAPQ >= 20 and no
  other copy on the contig, `RefIndex.block_is_repeat`: round 12/13's rule); a copy of a repeat names no position and
  counts as novel for typing (M61: a block inside a repeat copy anchors nothing);
- the backbone of a two-sided path is the maximal collinear chain of placed blocks (weighted by length, both host
  anchors forced): the in-place reference, so the material outside it is "what moved" and the reading that moves the
  fewest bases wins (translocation.py's `one_reading_per_junction_set` convention, as a weighted LIS);
- every gap between consecutive backbone blocks is one departure: d reference bases skipped, m query bases of
  material; d >= REP_MIN alone is a deletion, m >= REP_MIN alone an insertion (the overlap bases of a target-site
  duplication appended: M55's body + O), both a replacement, an inverted copy of the gap an inversion (M33's
  whole-sequence rule), a second copy of the block right before the departure a tandem duplication, material holding
  a placed block from elsewhere a host-derived insertion (H1-H8 of the host-block set, M74's compound form: ONE record
  with the whole material as its ALT);
- several departures on one path are several events of one haplotype (258_L's four deletions; M32's INS + DEL);
  departures separated by array sequence are one net operation (M67's convention, the band it measured);
- an insertion is written where the haplotype is invariant under the move (`canonical_insertion`): the exact
  common suffix of the left flank and the ALT (M55's rotation) and nothing else. M68's prefix probe moved
  hostblock_s1 69564's [block][novel] insertion 1.7 kb left to a haplotype no read carries; M68's approximate band
  (M195) moved an insertion over a diverged array copy (0.80-0.97) to a molecule the reads contradict at 6-23 sites.
  A tandem array around the placement is context (refine's TANDEM_REPEAT), never a move.
No new threshold: REP_MIN (50, the SV floor and junction noise), MARGIN (200), CLIP_TOL (500, the TSD band), the
0.95 copy identity, MAPQ 20, _ARRAY_COPY_ID (0.8, M67's band), `bridge.error_budget`.
"""
from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Optional

import mappy
import pysam

from . import confseq, platform
from .signals import (REP_MIN, _parse_sa, _cigar_str_spans, in_place_pieces, junction_sa_segments, read_identity,
                      alignment_defines_junction, alignment_junction_is_read)

OVERLAP_CTX = 30             # reference bases after a junction overlap aligned with it to fix the overlap's end in the read (M195)

MARGIN = 200             # a crossing read's bases on each side of a junction (the audit's W; finddel/graph.py)
LARGE = 50               # inserted + deleted bases inside the crossing window that break a crossing (the audit's LARGE)
CLIP_TOL = 500           # the target-site duplication band (candidates.py clip_tol): the L junction may sit this far before R
MIN_MAPQ = 20
COPY_ID = 0.95           # a reference copy at this identity is a repeat copy (RefIndex) / a divergent block below it
DIVERGENT_MIN = 2000     # a stretch this long with no map-hifi placement is scanned with asm20 (M17's relatives)
FLANK = 2000             # host flank around a junction kept in a consensus and in the local window
_ARRAY_COPY_ID = 0.8     # spacer-in-payload identity: measured band on HG002 chr20-22 (refine's M67)
RC = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")

# Counters of `finddel big-events --profile` (molecules._prof_begin resets them at the start of a breakend group and
# `_prof_end` reads them at its end): plain integer increments at the call sites below, read by no output path.
PROF: dict = {}


def _prof_reset() -> None:
    PROF.update(describe=0, msa=0, msa_bases=0, msa_bases_whole=0, window_sides=0, window_windowed=0,
                window_refused_parts=0, window_refused_block=0, window_refused_marks=0, window_refused_beyond=0,
                window_voted=0)


_prof_reset()


def revcomp(s: str) -> str:
    return s.translate(RC)[::-1]


# ------------------------------------------------------------------------------------------------- data
@dataclass
class Piece:
    kind: str                    # "ref" | "novel"
    q_st: int                    # 0-based half-open on the haplotype
    q_en: int
    contig: str = ""             # ref pieces: 1-based closed reference interval, reference orientation
    r_st: int = 0
    r_en: int = 0
    strand: int = 1
    placed: bool = False         # unique placement (MAPQ >= 20 and no other copy on the contig); False = a repeat copy
    divergent: bool = False      # placed only by the asm20 scan below COPY_ID: a relative's version, names no position
    identity: float = 0.0
    mapq: int = 0
    backbone: bool = False
    copy: bool = False           # cut off a hit the aligner chained into the host continuation: a second copy of the block before it

    @property
    def qlen(self) -> int:
        return self.q_en - self.q_st

    def __str__(self) -> str:
        if self.kind == "novel":
            return f"novel:{self.qlen}"
        tag = "div" if self.divergent else ("ref" if self.placed else "rep")
        return f"{tag}:{self.contig}:{self.r_st}-{self.r_en}:{'+' if self.strand == 1 else '-'}"


@dataclass
class Path:
    seq: str
    contig: str
    pieces: list                                   # query order, contiguous, covering seq
    left: str = "novel"                            # host | elsewhere | novel | repeat | divergent
    right: str = "novel"
    jr: Optional[int] = None                       # last host base before the first departure (1-based)
    jl: Optional[int] = None                       # first host base after the last return (1-based)
    anchoring: str = "foreign"                     # two_sided | one_sided_R | one_sided_L | foreign
    far_anchor: Optional[tuple] = None             # one-sided: (contig, r_st, r_en, strand) of the placed block at the free end
    jr_q: Optional[int] = None                     # haplotype index right after the left host anchor (the R junction)
    jl_q: Optional[int] = None                     # haplotype index of the right host anchor's first base (the L junction)
    bounds: Optional[tuple] = None                 # (left, right) anchor piece indices when anchored at its own junction (classify_ends)
    material_block: Optional[tuple] = None         # (r_st, r_en) of a host block read as inserted material, not host in place (molecules.Walker._in_place, M95)

    def to_string(self) -> str:
        return "|".join(str(p) for p in self.pieces)

    @property
    def host_pieces(self) -> list:
        return [p for p in self.pieces if p.kind == "ref" and p.placed and p.contig == self.contig and p.strand == 1]


@dataclass
class Event:
    type: str                    # DEL | INS | REP | INV | DUP
    start: int                   # table convention: DEL/REP/INV/DUP 1-based closed affected interval; INS start = end = base before
    end: int
    alt: str = ""                # inserted bases as they read at `start` (INS / REP)
    ins_size: int = 0
    homlen: int = 0              # overlap of the two host anchors at this departure (TSD / micro-homology)
    jr: int = 0                  # the reads' junction bases: R = departure base, L = return base
    jl: int = 0
    source: str = ""             # host-derived: "contig:s-e:+|-" of the placed block(s) inside the ALT (';'-joined)
    extras: tuple = (0, 0)       # novel bases before / after the placed material (M74's compound form)
    repeat_copies: tuple = ()    # lengths of unplaced reference copies inside the ALT
    host_derived: bool = False
    merged: int = 0              # > 1: departures of one array merged into this net operation (M67)
    q_st: int = 0                # the material on the haplotype (0-based half-open)
    q_en: int = 0

    @property
    def size(self) -> int:
        return self.ins_size if self.type == "INS" else self.end - self.start + 1

    @property
    def source_strand(self) -> str:
        return self.source.rsplit(":", 1)[1] if self.source else ""


# ------------------------------------------------------------------------------------------------- describe
# map-hifi's own scoring (-A1 -B4 -O6,26 -E2,1): what minimap2 itself calls aligned
_MATCH, _MISMATCH = 1, 4


def _gap_cost(n: int) -> int:
    return min(6 + 2 * n, 26 + n)


def _cs_ops(cs: str) -> list:
    """A cs string as [(kind, length)]: '=' matches, 'X' mismatch, 'I' / 'D' indels."""
    out = []
    for m in re.finditer(r"(:[0-9]+)|(\*[a-z][a-z])|(\+[a-z]+)|(-[a-z]+)|(~[a-z]{2}[0-9]+[a-z]{2})", cs):
        t = m.group(0)
        if t[0] == ":":
            out.append(("=", int(t[1:])))
        elif t[0] == "*":
            out.append(("X", 1))
        elif t[0] == "+":
            out.append(("I", len(t) - 1))
        elif t[0] == "-":
            out.append(("D", len(t) - 1))
        else:
            out.append(("D", int(re.search(r"[0-9]+", t).group(0))))
    return out


def _best_span(ops: list) -> tuple:
    """The contiguous run of ops with the highest map-hifi score (Kadane): a piece's ends are where minimap2's own
    local scoring would have ended it. Returns (i, j) op indices (half-open) and the score."""
    best, bi, bj = 0, 0, 0
    cur, ci = 0, 0
    for k, (kind, n) in enumerate(ops):
        w = n * _MATCH if kind == "=" else (-_MISMATCH if kind == "X" else -_gap_cost(n))
        if cur <= 0:
            cur, ci = 0, k
        cur += w
        if cur > best:
            best, bi, bj = cur, ci, k + 1
    return bi, bj, best


def _split_hit(h, q_off: int, min_piece: int) -> list:
    """One mappy hit as collinear blocks (q_st, q_en, r_st0, r_en0, identity) split at every I / D of at least
    `min_piece`: map-hifi chains across an insertion of kilobases in one hit, and the departure must become a gap
    between pieces. Forward query coordinates on both strands (a reverse hit's cs runs along the reverse-complemented
    query, i.e. downwards on the forward axis).

    Each piece is judged by its OWN columns (2026-10-05): minimap2 writes a replacement of unrelated sequence inside
    one chain as I-M-D with forced M columns of random mismatches (a 150 bp interval replaced by a random 1,200 bp
    insert read as 485I 76M 573I 150D, the 76 "matched" columns being 57 mismatches), and the whole hit's identity
    passed those columns as a placed reference block; the flanks ended 34 mismatch-dense columns inside the insert.
    A piece is trimmed to its best-scoring span under map-hifi's own scoring and is a piece only when that span
    keeps `min_piece` bases on both axes; its identity is its own."""
    cs = getattr(h, "cs", None)
    if not cs:
        return [(h.q_st + q_off, h.q_en + q_off, h.r_st, h.r_en, None)]
    ops = _cs_ops(cs)
    sgn = 1 if h.strand == 1 else -1
    # cut at large indels: segments of ops between them, with their start coordinates
    segs, cur = [], []
    q = h.q_st if h.strand == 1 else h.q_en
    r = h.r_st
    seg_q, seg_r = q, r
    for kind, n in ops:
        if kind in ("I", "D") and n >= min_piece:
            segs.append((seg_q, seg_r, cur)); cur = []
            if kind == "I":
                q += sgn * n
            else:
                r += n
            seg_q, seg_r = q, r
            continue
        cur.append((kind, n))
        if kind in ("=", "X"):
            q += sgn * n; r += n
        elif kind == "I":
            q += sgn * n
        else:
            r += n
    segs.append((seg_q, seg_r, cur))
    blocks = []
    for q0, r0, sops in segs:
        if not sops:
            continue
        i, j, score = _best_span(sops)
        if score <= 0:
            continue
        qa, ra = q0, r0
        for kind, n in sops[:i]:
            if kind in ("=", "X", "I"):
                qa += sgn * n
            if kind in ("=", "X", "D"):
                ra += n
        qb, rb = qa, ra
        match = mism = gaps = 0
        for kind, n in sops[i:j]:
            if kind in ("=", "X", "I"):
                qb += sgn * n
            if kind in ("=", "X", "D"):
                rb += n
            if kind == "=":
                match += n
            elif kind == "X":
                mism += n
            else:
                gaps += n
        qs, qe = (qa, qb) if h.strand == 1 else (qb, qa)
        if qe - qs >= min_piece and rb - ra >= min_piece:
            blocks.append((qs + q_off, qe + q_off, ra, rb, match / max(match + mism + gaps, 1)))
    return blocks


class _Hit:
    __slots__ = ("q_st", "q_en", "r_st", "r_en", "ctg", "strand", "mapq", "identity", "forced", "tier", "divergent", "placed", "weight")

    def __init__(self, q_st, q_en, r_st, r_en, ctg, strand, mapq, identity, tier):
        self.q_st, self.q_en, self.r_st, self.r_en = q_st, q_en, r_st, r_en      # r: 0-based half-open
        self.ctg, self.strand, self.mapq, self.identity, self.tier = ctg, strand, mapq, identity, tier
        self.forced = False; self.divergent = False; self.placed = False; self.weight = 0.0


def _hits_of(idx, query: str, q_off: int, ctg_override: Optional[str], tier: int, min_piece: int, r_off: int = 0) -> list:
    out = []
    for h in idx.map(query, cs=True):
        # a hit without cs (never from mappy with cs=True; kept for stand-ins): the blocks' identity without the
        # split-out large indels in the denominator
        large = sum(ln for ln, op in (h.cigar or []) if op in (1, 2) and ln >= min_piece)
        ident = h.mlen / max(h.blen - large, 1)
        for qs, qe, rs, re_, own in _split_hit(h, q_off, min_piece):
            out.append(_Hit(qs, qe, rs + r_off, re_ + r_off, ctg_override or h.ctg, h.strand, h.mapq,
                            ident if own is None else own, tier))
    return out


def _memo_hits(ref_index, key: tuple, compute) -> list:
    """`compute()`'s hits through a memo kept on `ref_index` (a pure function of the index and the key): fresh _Hit
    objects every call, since describe sets their flags. Without an attribute dict on `ref_index`, no memo.

    describe maps one haplotype up to three times for one allele (walk with the group's expectations, with the
    breakend's alone, without any), and _split_landing / crossing_read describe it again; only the expectations,
    which act after the mapping, differ, and when the hint window is the same the hits are too. Inside a tandem array
    one map-hifi mapping of a 10 kb consensus costs 0.2-0.6 s (fp d100_none, 2026-10-08: 52 of 158 window mappings
    repeated one already made, 11 s)."""
    memo = getattr(ref_index, "_describe_hits", None)
    if memo is None:
        try:
            memo = ref_index._describe_hits = {}
        except AttributeError:
            return compute()
    v = memo.get(key)
    if v is None:
        v = tuple((h.q_st, h.q_en, h.r_st, h.r_en, h.ctg, h.strand, h.mapq, h.identity, h.tier) for h in compute())
        if len(memo) >= _HITS_MEMO_MAX:
            memo.clear()
        memo[key] = v
    return [_Hit(*t) for t in v]


_HITS_MEMO_MAX = 50000


def _digest(seq: str) -> bytes:
    import hashlib
    return hashlib.blake2b(seq.encode(), digest_size=20).digest()


def _window_hits(ref_index, contig: str, w0: int, w1: int, seq: str, min_piece: int) -> list:
    """Tier 1 of describe: `seq` mapped on the reference window [w0, w1) of `contig` alone."""
    wseq = ref_index.block_seq(contig, w0, w1)
    if not (wseq and len(wseq) >= min_piece):
        return []
    win = mappy.Aligner(seq=wseq.upper(), preset=platform.active().map_preset)
    if not win:
        return []
    return _hits_of(win, seq, 0, contig, 1, min_piece, r_off=w0)


def _uncovered(L: int, hits: list, min_len: int) -> list:
    """Query stretches of at least `min_len` bases no hit covers."""
    cov = sorted((h.q_st, h.q_en) for h in hits)
    out, cur = [], 0
    for a, b in cov:
        if a - cur >= min_len:
            out.append((cur, a))
        cur = max(cur, b)
    if L - cur >= min_len:
        out.append((cur, L))
    return out


def _schedule(hits: list, slack: int) -> list:
    """Weighted interval scheduling on the query axis: the chain of hits of maximal total weight whose intervals
    overlap by at most `slack` bases (a junction homology aligned twice). Forced hits carry a weight no chain
    without them can reach.

    best[i] = weight_i + the best chain among ALL earlier hits ending at or before q_st + slack, read off a prefix
    maximum over the (q_en, q_st)-sorted hits (M166, 2026-10-14: the first version took the chain ending AT the last
    compatible hit, so a weak hit wedged right before hit i and incompatible with the good earlier chain forced i
    onto the weak chain; a short repeat-copy hit between two host blocks dropped the host return of a real
    deletion / insertion). Ties: among equally heavy chains the one ending EARLIEST wins (the prefix maximum
    advances on a strictly heavier chain only, and the final answer is the first maximum), so the result is a
    function of the sorted hits alone, whatever the input order. The predecessor is always an earlier index
    (bisect bounded to [0, i)), so no hit is its own predecessor and the back-trace ends (888988d)."""
    hs = sorted(hits, key=lambda h: (h.q_en, h.q_st))
    n = len(hs)
    if n == 0:
        return []
    ends = [h.q_en for h in hs]
    best = [0.0] * n; prev = [-1] * n
    pm_val = [0.0] * n; pm_arg = [-1] * n           # pm_val[k] = max(best[0..k]), pm_arg[k] its (earliest) index
    for i, h in enumerate(hs):
        # the predecessor is the best chain among the EARLIER hits (index < i) ending at or before q_st + slack; a
        # search over all hits let a piece of exactly `slack` query bases pick itself (prev[i] == i) and the
        # back-trace below never ended (ERR13656089 1_L group 597: big-events at 240 GB)
        j = bisect_right(ends, h.q_st + slack, 0, i) - 1
        if j >= 0:
            best[i] = pm_val[j] + h.weight; prev[i] = pm_arg[j]
        else:
            best[i] = h.weight; prev[i] = -1
        if i > 0 and pm_val[i - 1] >= best[i]:
            pm_val[i] = pm_val[i - 1]; pm_arg[i] = pm_arg[i - 1]
        else:
            pm_val[i] = best[i]; pm_arg[i] = i
    # best chain ending at any i (chains need not end at the last hit); ties -> the earliest-ending chain
    i = pm_arg[n - 1]
    chain = []
    while i >= 0:
        chain.append(hs[i]); i = prev[i]
    return sorted(chain, key=lambda h: h.q_st)


def describe(seq: str, contig: str, ref_index, hint_lo: Optional[int] = None, hint_hi: Optional[int] = None,
             expect_r: Optional[int] = None, expect_l: Optional[int] = None, min_piece: int = REP_MIN,
             flank: int = FLANK, jc: Optional[int] = None, side: Optional[str] = None) -> Path:
    """Align one haplotype to the reference and return its `Path` (module docstring).

    `hint_lo` / `hint_hi`: the 1-based reference window the molecule's host flanks are expected in (the junction
    cluster's positions); `expect_r` / `expect_l`: the junction bases the host anchors must reach for an end to count
    as host (`None` = any collinear return). Three aligner tiers: (1) a local window around the hints (map-hifi on
    the window alone: host flanks, tandem copies, TSDs, arrays, cheaply and without the whole-reference index's
    secondary selection); (2) every stretch of at least `min_piece` bases left uncovered, on the whole-reference
    map-hifi index: placed iff MAPQ >= 20 and the block has no other copy on its contig, else a repeat copy; (3) a
    stretch of at least DIVERGENT_MIN bases still uncovered, on the asm20 index with no identity ceiling: a hit on
    this contig below COPY_ID is a divergent relative's version of the host (M17): a walk-off for the extension,
    novel for typing, never a far anchor. Chains are resolved by weighted interval scheduling on the query (weight =
    matching bases; an expected-flank hit is forced), an overlap of at most REP_MIN between kept chains is junction
    homology, a longer one trims the later chain; collinear ref pieces with a gap below REP_MIN on both axes merge
    (signals.py's own rule for small indels); a placed block shorter than `min_piece` is never a piece. `jc` /
    `side`: the haplotype index of the junction whose reads the haplotype is the consensus of and the side of its
    breakend (an allele's own junction): the ends are anchored there (`classify_ends`)."""
    PROF["describe"] += 1
    seq = seq.upper()
    L = len(seq)
    hits: list = []
    clen = ref_index.contig_length(contig) if hasattr(ref_index, "contig_length") else None
    if hint_lo is not None and hint_hi is not None and L >= min_piece:
        w0 = max(0, min(hint_lo, hint_hi) - 1 - flank - L)
        w1 = max(hint_lo, hint_hi) + flank + L
        if clen is not None:
            w1 = min(w1, clen)
        hits += _memo_hits(ref_index, ("win", contig, w0, w1, _digest(seq), min_piece),
                           lambda: _window_hits(ref_index, contig, w0, w1, seq, min_piece))
    for a, b in _uncovered(L, hits, min_piece):
        q = seq[a:b]
        hits += _memo_hits(ref_index, ("idx", _digest(q), a, min_piece),
                           lambda: _hits_of(ref_index.idx, q, a, None, 2, min_piece))
    for a, b in _uncovered(L, hits, DIVERGENT_MIN):
        q = seq[a:b]
        for h in _memo_hits(ref_index, ("scan", _digest(q), a, min_piece),
                            lambda: _hits_of(ref_index.scan_idx, q, a, None, 3, min_piece)):
            if h.identity < COPY_ID:
                h.divergent = True
            hits.append(h)
    # placement, forcing, weights
    for h in hits:
        if h.identity < COPY_ID:
            h.divergent = True                 # a relative's version of the host, whatever index found it (M17)
        if h.divergent:
            h.placed = False
        elif h.tier == 1:
            h.placed = not ref_index.block_is_repeat(h.ctg, h.r_st, h.r_en)
        else:
            h.placed = h.mapq >= ref_index.min_mapq and not ref_index.block_is_repeat(h.ctg, h.r_st, h.r_en)
        if h.ctg == contig and h.strand == 1:
            if expect_r is not None and h.q_st <= min_piece and abs(h.r_en - expect_r) <= min_piece:
                h.forced = True; h.placed = True
            if expect_l is not None and L - h.q_en <= min_piece and abs(h.r_st + 1 - expect_l) <= min_piece:
                h.forced = True; h.placed = True
        h.weight = (h.q_en - h.q_st) * max(h.identity, 0.5) + (1e9 if h.forced else 0.0) + (1.0 if h.placed else 0.0)
    chain = _schedule(hits, min_piece)
    # pieces in query order, overlaps trimmed from the later hit, gaps as novel pieces
    pieces: list = []
    cur = 0
    for h in chain:
        qs, qe, rs, re_ = h.q_st, h.q_en, h.r_st, h.r_en
        if pieces and pieces[-1].q_en > qs:
            ov = pieces[-1].q_en - qs
            qs += ov
            if h.strand == 1:
                rs += ov
            else:
                re_ -= ov
        if qe - qs < min_piece or re_ - rs <= 0:
            continue
        if qs > cur:
            pieces.append(Piece("novel", cur, qs))
        prev = pieces[-1] if pieces and pieces[-1].kind == "ref" else None
        if (prev is not None and prev.placed and not prev.divergent and h.strand == 1 and prev.strand == 1
                and h.ctg == prev.contig and rs < prev.r_en - min_piece and re_ > prev.r_en + min_piece):
            # the aligner chained a second copy of the block before the departure INTO the host continuation
            # (q: [..a][a-k+1..a][a+1..] as one hit [a-k+1..]): the copy is material, the continuation the
            # anchor; cut the hit where it passes the previous PLACED host block's end. An unplaced repeat copy (a
            # native copy of the inserted element elsewhere in the hit's reference span, M175) or a divergent
            # relative's block is no anchor: where it ends says nothing about where this hit's own copy begins
            cut = prev.r_en - rs                                                  # query bases of the copy
            pieces.append(Piece("ref", qs, qs + cut, h.ctg, rs + 1, prev.r_en, 1, h.placed, h.divergent, h.identity, h.mapq, copy=True))
            qs += cut; rs = prev.r_en
        pieces.append(Piece("ref", qs, qe, h.ctg, rs + 1, re_, h.strand, h.placed, h.divergent, h.identity, h.mapq))
        cur = qe
    if cur < L:
        pieces.append(Piece("novel", cur, L))
    pieces = _merge_collinear(pieces, min_piece)
    pieces = _host_continuations(pieces, seq, contig, ref_index)
    path = Path(seq, contig, pieces)
    classify_ends(path, expect_r, expect_l, jc=jc, side=side)
    return path


def _is_host(p: Piece, contig: str) -> bool:
    return p.kind == "ref" and p.placed and not p.divergent and p.contig == contig and p.strand == 1


def _host_continuations(pieces: list, seq: str, contig: str, ref_index) -> list:
    """Material between two host blocks that IS the reference in place between them is no material: the stretches
    `signals.in_place_pieces` reads there (the one reading rule the split signals and `junction_query` share) are
    host pieces. A stretch adjacent to a block on both axes is that block's continuation: minimap2 does not always
    extend a chain's end into the bases a neighbouring chain left (a 20 kb deletion's read [..401513][421514..] was
    split as [..401513] + [421591..], its 77 bases 421514-421590 a novel piece; in the consensus of the same cell the
    right chain began only after a 1,029 bp IS copy placed at its other copy, so the molecule ref[..401513] +
    ref[421514..] was a REP 401514-422637 with a 1,118 bp insert, cpr / near / prophage s3). A stretch in the middle
    is a spacer the molecule's two events left in place (prophage_s3: [..401513][421514-421606][422638..], a 20 kb
    deletion and an IS deletion 93 bp after it, read as one REP 401514-422635 with the 93 bp spacer as its insert):
    a placed host piece of its own, so `events_from_path` writes the departures on either side of it. Only between
    two host blocks: an end of the molecule keeps the aligner's reading (a junction homology is the overlap of two
    anchors). The material outside the stretches keeps its pieces (a repeat copy, a far block, novel bases); a piece
    the reading cuts keeps only its uncut part, as novel."""
    hosts = [k for k, p in enumerate(pieces) if _is_host(p, contig)]
    if len(hosts) < 2:
        return pieces
    bir = getattr(ref_index, "block_is_repeat", None)
    out = list(pieces)
    repl: dict = {}
    for a, b in zip(hosts, hosts[1:]):
        if b - a < 2:
            continue
        A, B = out[a], out[b]
        base, end = A.q_en, B.q_st
        found = in_place_pieces(seq[base:end], contig, A.r_en, B.r_st, A.identity, B.identity, ref_index.block_seq, bir)
        if not found:
            continue
        ident = min(A.identity, B.identity)
        hosts_new = []
        for q0, q1, rf, rl in found:
            if q0 == 0 and rf == A.r_en + 1 and not hosts_new:
                A.r_en, A.q_en = rl, base + q1
            elif base + q1 == end and rl == B.r_st - 1:
                B.r_st, B.q_st = rf, base + q0
            else:
                hosts_new.append(Piece("ref", base + q0, base + q1, contig, rf, rl, 1, True, identity=ident,
                                       mapq=min(A.mapq, B.mapq)))
        mids = []
        cuts = [(A.q_en, A.q_en)] + [(h.q_st, h.q_en) for h in hosts_new] + [(B.q_st, B.q_st)]
        for (_s0, e0), (s1, _e1) in zip(cuts, cuts[1:]):
            for p in out[a + 1:b]:                     # the material outside the reading keeps its own pieces
                lo, hi = max(p.q_st, e0), min(p.q_en, s1)
                if hi <= lo:
                    continue
                if (lo, hi) == (p.q_st, p.q_en):
                    mids.append(p)
                else:
                    mids.append(Piece("novel", lo, hi))
        repl[a] = (b, sorted(mids + hosts_new, key=lambda p: p.q_st))
    res, k = [], 0
    while k < len(out):
        res.append(out[k])
        if k in repl:
            b, mids = repl[k]
            res += mids
            k = b
            continue
        k += 1
    return res


def _collinear(a: Piece, b: Piece, slack: int) -> bool:
    """b continues a on the reference within `slack` on both axes (same contig, strand, placement class)."""
    if a.kind != "ref" or b.kind != "ref" or a.contig != b.contig or a.strand != b.strand or a.placed != b.placed or a.divergent != b.divergent:
        return False
    if a.copy:
        return False                               # the cut copy stays a piece of its own (describe)
    qgap = b.q_st - a.q_en
    rgap = (b.r_st - a.r_en - 1) if a.strand == 1 else (a.r_st - b.r_en - 1)
    return abs(qgap) < slack and abs(rgap) < slack


def _merge_collinear(pieces: list, slack: int) -> list:
    out: list = []
    i = 0
    while i < len(pieces):
        p = pieces[i]
        if out and out[-1].kind == "ref" and p.kind == "ref" and _collinear(out[-1], p, slack):
            a = out[-1]
            a.q_en = p.q_en
            if a.strand == 1:
                a.r_en = p.r_en
            else:
                a.r_st = p.r_st
            a.identity = min(a.identity, p.identity); a.mapq = min(a.mapq, p.mapq)
            i += 1; continue
        if (out and out[-1].kind == "ref" and p.kind == "novel" and p.qlen < slack and i + 1 < len(pieces)
                and pieces[i + 1].kind == "ref" and _collinear(out[-1], pieces[i + 1], slack)):
            i += 1; continue                       # a sub-floor novel gap between two collinear blocks: an indel
        out.append(Piece(**{k: getattr(p, k) for k in Piece.__dataclass_fields__}))
        i += 1
    # re-number novel pieces over the gaps the merge left
    fixed: list = []
    cur = 0
    for p in out:
        if p.kind == "novel":
            continue
        if p.q_st > cur:
            fixed.append(Piece("novel", cur, p.q_st))
        fixed.append(p); cur = p.q_en
    if out and cur < out[-1].q_en:
        fixed.append(Piece("novel", cur, out[-1].q_en))
    return fixed or out


def classify_ends(path: Path, expect_r: Optional[int] = None, expect_l: Optional[int] = None, tsd: int = CLIP_TOL,
                  jc: Optional[int] = None, side: Optional[str] = None) -> None:
    """Sets `left`, `right`, `jr`, `jl`, `anchoring`, `far_anchor` (and `bounds`). An end is host when its outermost
    piece is a placed reference block of this contig on the + strand reaching the sequence end within REP_MIN and,
    when expected, reaching the expected junction within REP_MIN (without an expectation the second host end must be
    collinear with the first: a return anywhere downstream, or up to a TSD before the departure); `elsewhere` when
    placed at another locus / strand / contig; `repeat` for an unplaced copy, `divergent`, else `novel`. With the
    haplotype's own junction (`jc`, `side`) a path the outermost pieces do not anchor at both ends is anchored at that
    junction (`_anchor_at_junction`)."""
    seq_len = len(path.seq)
    pcs = path.pieces
    if not pcs:
        path.left = path.right = "novel"; path.anchoring = "foreign"; return

    def kind_of(p: Piece, at_start: bool) -> str:
        if p.kind == "novel":
            return "novel"
        edge_ok = (p.q_st <= 2 * REP_MIN) if at_start else (seq_len - p.q_en <= 2 * REP_MIN)
        if not edge_ok:
            return "novel"
        if p.divergent:
            return "divergent"
        if not p.placed:
            return "repeat"
        return "placed"

    first, last = pcs[0], pcs[-1]
    # a sub-floor novel stub at either end is alignment end noise (a diverged block's last bases): the end is the
    # ref piece behind it
    if first.kind == "novel" and first.qlen <= REP_MIN and len(pcs) > 1:
        first = pcs[1]
    if last.kind == "novel" and last.qlen <= REP_MIN and len(pcs) > 1:
        last = pcs[-2]
    lk, rk = kind_of(first, True), kind_of(last, False)
    # an outer repeat copy of this contig beyond a placed host block is this genome's material (another event of the
    # molecule, an element inserted there), not a departure from the host: the end is anchored at that block. Only
    # NOVEL ends say a molecule leaves the host (a foreign genome). prophage s1 456702: cell 6 carries an IS insertion
    # at 454454 and the prophage at 456642; the R reads' near side ran 2.2 kb through host into the IS copy and ended
    # there, and [IS copy][host][prophage] was called FOREIGN
    # The repeat copy must lie OUTSIDE that block with the path's other end elsewhere: [host][IS copy] is an IS
    # insertion seen from one side, its copy the material, and the block is the only anchor (the reference itself
    # otherwise).
    f0, l0, lk0, rk0 = first, last, lk, rk
    pi = next((k for k, p in enumerate(pcs) if p is first), 0)
    if lk == "repeat" and pi + 1 < len(pcs):
        nxt = pcs[pi + 1]
        if nxt.kind == "ref" and nxt.placed and not nxt.divergent and nxt.contig == path.contig and nxt.strand == 1:
            first, lk = nxt, "placed"
    pj = next((k for k, p in enumerate(pcs) if p is last), len(pcs) - 1)
    if rk == "repeat" and pj - 1 >= 0:
        prv = pcs[pj - 1]
        if prv.kind == "ref" and prv.placed and not prv.divergent and prv.contig == path.contig and prv.strand == 1:
            last, rk = prv, "placed"
    if first is last and (first is not f0 or last is not l0):
        first, last, lk, rk = f0, l0, lk0, rk0
    # an anchor reaches its expected junction when it ends there within REP_MIN or runs past it (the reference
    # itself; the host continuation after a tandem copy)
    left_host = (lk == "placed" and first.contig == path.contig and first.strand == 1
                 and (expect_r is None or first.r_st - REP_MIN <= expect_r <= first.r_en + REP_MIN))
    right_host = (rk == "placed" and last.contig == path.contig and last.strand == 1
                  and (expect_l is None or last.r_st - REP_MIN <= expect_l <= last.r_en + REP_MIN))
    if right_host and expect_l is None and left_host and first is not last:
        right_host = last.r_st >= first.r_en - tsd + 1 and last.r_st > first.r_st
    if left_host and expect_r is None and right_host and first is not last and expect_l is not None:
        left_host = first.r_en <= last.r_st + tsd - 1 and first.r_st < last.r_st
    path.left = "host" if left_host else ("elsewhere" if lk == "placed" else lk)
    path.right = "host" if right_host else ("elsewhere" if rk == "placed" else rk)
    path.jr = first.r_en if left_host else None
    path.jl = last.r_st if right_host else None
    path.jr_q = first.q_en if left_host else None
    path.jl_q = last.q_st if right_host else None
    if first is last and left_host and right_host:
        path.anchoring = "two_sided"                # the reference itself
    elif left_host and right_host:
        path.anchoring = "two_sided"
    elif left_host:
        path.anchoring = "one_sided_R"
        path.far_anchor = (last.contig, last.r_st, last.r_en, "+" if last.strand == 1 else "-") if rk == "placed" else None
    elif right_host:
        path.anchoring = "one_sided_L"
        path.far_anchor = (first.contig, first.r_st, first.r_en, "+" if first.strand == 1 else "-") if lk == "placed" else None
    else:
        path.anchoring = "foreign"
    if jc is not None and side in ("R", "L") and path.anchoring != "two_sided":
        _anchor_at_junction(path, jc, side, expect_r, expect_l, (first, lk) if side == "R" else (last, rk),
                            (last, rk) if side == "R" else (first, lk))


def _follows(a: Piece, b: Piece, tsd: int = CLIP_TOL) -> bool:
    """b continues the host after a on the reference (classify_ends' / the backbone's collinearity: a return anywhere
    downstream, or up to a target-site duplication before a's end)."""
    return b.r_st > a.r_st and b.r_st > a.r_en - tsd


def _chain(pcs: list, cand: list, forced: set) -> list:
    """Indices of the maximum-total-length chain of `cand` pieces increasing along the query and collinear on the
    reference (`_follows`), every piece of `forced` included where the chain allows it."""
    w = {i: pcs[i].qlen + (1e9 if i in forced else 0) for i in cand}
    best = {}; prev = {}
    for i in cand:
        best[i], prev[i] = w[i], -1
        for j in cand:
            if j >= i:
                break
            if _follows(pcs[j], pcs[i]) and best[j] + w[i] > best[i]:
                best[i], prev[i] = best[j] + w[i], j
    i = max(cand, key=lambda k: best[k])
    chain = []
    while i >= 0:
        chain.append(i); i = prev[i]
    return sorted(chain)


def _anchor_at_junction(path: Path, jc: int, side: str, expect_r: Optional[int], expect_l: Optional[int],
                        near_end: tuple, far_end: tuple) -> None:
    """A junction is anchored by the host blocks beside it, not by its consensus's far ends (2026-10-06). The
    consensus of one junction's reads runs as far as min_support of them carry it, and a molecule carrying a second
    event within a read's reach runs on across it: its outermost piece is then the other event's material or a block
    placed elsewhere, and the junction was called one-sided at the deletion's far block (circle_s3 257589: 34 carriers,
    `novel:427|ref:250846-257588|ref:260589-267514`, the 427 bases the end of the 38 kb insertion at 250845 that two
    long reads of cell 8 reach), one-sided with a far anchor behind it (hostblock_s1 648029: `...|664805-666135|
    271591-275787`, the H7 host-copy insertion at 666135 beyond the deletion's return), or FOREIGN / one-sided at the
    other event's junction and handed to that group (circle_s3 331474: `ref:..328318|IS copy|ref:328319-331474|novel`).
    The host in place is the molecule's backbone: the maximum collinear chain of host blocks (`_chain`), its outermost
    host blocks forced when they follow each other (a block placed between them is material: [host][block from
    elsewhere][host] is an insertion of the block, whatever junction the reads were fetched at - M72's shape), else
    the chain through the block beside the junction (an outermost block that does not follow the other is another
    event's: hostblock_s1 666135 R, `ref:..648028|ref:664804-666135|ref:271591-276221`, the H7 insertion's own junction
    after the deletion, whose 4.6 kb far block outweighed the 3.7 kb chain the junction lies on). The junction's near
    anchor is the backbone block ending (R) / beginning (L) at `jc` within REP_MIN that reaches the expected junction.
    Its far anchor is the next backbone block on the other side - the first reaching the expected junction when there
    is one; without an expectation only the outermost block (the consensus ends in it), or a block right at the
    junction with host lying past it (a deletion's return: hostblock_s1's 664805-666135 before the H7 block), since
    [A][J][material][a collinear block][more] is as well a host-derived block inside an insertion (M72's reading, the
    outermost rule's answer) as a replacement's return. Two-sided between them; the material beyond either block is
    another event of the molecule: written as its own (compound) event when the molecule's outermost piece on that
    side lies on the backbone (anchored in host beyond it), else left to its own group (`bounds`: events_from_path
    writes the departures between the bounds only).
    With no far anchor the junction is one-sided at the near anchor when the molecule is host beyond it on its near
    side up to its near end (the backbone reaches the outermost piece there: an event in between, circle_s3 331474)
    or when the far side lands in host right at the junction (an adjacency, [material][A][J][block placed behind]);
    a near anchor between non-host material on both sides may be a foreign genome sharing stretches of host (M38 /
    M59) and keeps the outermost reading (`cis_views` decides). Without a near anchor at `jc` (a breakend inside
    material: an IS copy or a placed block) the outermost reading stands."""
    pcs, contig = path.pieces, path.contig
    host = [i for i, p in enumerate(pcs) if _is_host(p, contig)]
    edge = (lambda p: p.q_en) if side == "R" else (lambda p: p.q_st)
    near = [i for i in host if abs(edge(pcs[i]) - jc) <= REP_MIN]
    if not near:
        return
    a = min(near, key=lambda i: abs(edge(pcs[i]) - jc))
    f, l = host[0], host[-1]
    chain = _chain(pcs, host, {f, l} if f != l and _follows(pcs[f], pcs[l]) else {a})
    if a not in chain:
        return                                      # the block beside the junction is material between host in place
    k = chain.index(a)
    near_exp, far_exp = (expect_r, expect_l) if side == "R" else (expect_l, expect_r)
    reach = lambda p, e: e is None or p.r_st - REP_MIN <= e <= p.r_en + REP_MIN
    if not reach(pcs[a], near_exp):
        return
    far = chain[k + 1:] if side == "R" else chain[:k][::-1]
    fp, fk = far_end
    step = 1 if side == "R" else -1

    def next_piece(i: int) -> int:                  # the next piece past junction noise (sub-floor novel stubs)
        x = i + step
        while 0 <= x < len(pcs) and pcs[x].kind == "novel" and pcs[x].qlen <= REP_MIN:
            x += step
        return x

    def held_far(i: int) -> bool:                   # module rule: the consensus ends in it, or it is the junction's
        if pcs[i] is fp:                            # direct return with host beyond it
            return True
        beyond_i = range(i + 1, len(pcs)) if side == "R" else range(i)
        return next_piece(a) == i and any(_is_host(pcs[x], contig) for x in beyond_i)
    if far_exp is not None:
        b = next((i for i in far if reach(pcs[i], far_exp)), None)
    else:
        b = far[0] if far and held_far(far[0]) else None
    if b is not None:
        lo, hi = (a, b) if side == "R" else (b, a)
        # an outermost piece on the backbone anchors the molecule in host beyond: the events up to it are this
        # molecule's (written as compound events, as the outermost reading writes them: near_s1 480340, a deletion
        # whose cell-2 carriers also carry the IS inserted 56 bp past its return, `..480340|482882-482938|IS|482939..`)
        lo_end, hi_end = (near_end[0], fp) if side == "R" else (fp, near_end[0])
        blo = next((i for i in chain if i < lo and pcs[i] is lo_end), lo)
        bhi = next((i for i in chain if i > hi and pcs[i] is hi_end), hi)
        path.left = path.right = "host"
        # jr / jl are the junction's own anchors (crossing_read takes the insert between them); the bounds the events
        path.jr, path.jl, path.jr_q, path.jl_q = pcs[lo].r_en, pcs[hi].r_st, pcs[lo].q_en, pcs[hi].q_st
        path.anchoring, path.far_anchor, path.bounds = "two_sided", None, (blo, bhi)
        return
    npc = near_end[0]
    beyond = any(pcs[i] is npc for i in (chain[:k] if side == "R" else chain[k + 1:]))
    x = next_piece(a)
    lands = 0 <= x < len(pcs) and _is_host(pcs[x], contig)
    held = (path.anchoring == "one_sided_R" and path.jr_q == pcs[a].q_en) if side == "R" else \
           (path.anchoring == "one_sided_L" and path.jl_q == pcs[a].q_st)
    if held or not (beyond or lands):
        return
    A = pcs[a]                                      # the far end keeps the outermost reading (its kind, its far anchor)
    if (fp.q_st < A.q_en) if side == "R" else (fp.q_en > A.q_st):
        fk = "novel"                                # nothing beyond the junction but its own tail
    far_kind = "elsewhere" if fk == "placed" else fk
    fa_ = (fp.contig, fp.r_st, fp.r_en, "+" if fp.strand == 1 else "-") if fk == "placed" else None
    if side == "R":
        path.left, path.right, path.jr, path.jr_q, path.jl, path.jl_q = "host", far_kind, A.r_en, A.q_en, None, None
        path.anchoring = "one_sided_R"
    else:
        path.left, path.right, path.jl, path.jl_q, path.jr, path.jr_q = far_kind, "host", A.r_st, A.q_st, None, None
        path.anchoring = "one_sided_L"
    path.far_anchor, path.bounds = fa_, (a, a)


# ------------------------------------------------------------------------------------------------- events
def _backbone(path: Path) -> list:
    """Indices of the backbone pieces: the maximum-total-length chain of placed + strand same-contig pieces
    increasing along the query (each next r_st > prev r_st and > prev r_en - CLIP_TOL), both host anchors forced."""
    pcs = path.pieces
    cand = [i for i, p in enumerate(pcs) if p.kind == "ref" and p.placed and not p.divergent and p.contig == path.contig and p.strand == 1]
    if path.bounds is not None:                     # anchored at its own junction: the material beyond is another event's
        lo, hi = path.bounds
        cand = [i for i in cand if lo <= i <= hi]
        forced = {lo, hi}
    else:
        # the host anchors classify_ends found (`jr_q` / `jl_q`), not the path's first / last piece: behind a novel stub
        # or an outer repeat copy the forced index was no candidate and the LIS took a placed block from elsewhere for
        # the in-place host (hostblock_s1 978160: a crossing read `novel:2|ref:..978160|ref:877589-884448|novel|
        # ref:978161..` wrote a 92 kb REP from the block's end instead of the block's insertion)
        forced = set()
        if path.left == "host":
            forced |= {i for i in cand if pcs[i].q_en == path.jr_q} if path.jr_q is not None else {0}
        if path.right == "host":
            forced |= {i for i in cand if pcs[i].q_st == path.jl_q} if path.jl_q is not None else {len(pcs) - 1}
    if not cand:
        return []
    return _chain(pcs, cand, forced)


def _copy_within(a: str, b: str) -> float:
    """Identity of the shorter sequence's best placement inside the longer (edlib HW), bounded by the band."""
    import edlib
    if not a or not b:
        return 1.0 if not a else 0.0
    if len(a) > len(b):
        a, b = b, a
    k = int(len(a) * (1.0 - _ARRAY_COPY_ID)) + 1
    d = edlib.align(a.upper(), b.upper(), mode="HW", k=k)["editDistance"]
    return 0.0 if d < 0 else 1.0 - d / len(a)


def homology_split(skipped: str, mat: str) -> Optional[int]:
    """d = len(skipped) reference bases skipped beside an insert `mat`: when they are the material's own first k
    and last d - k bases they are junction homology and the departure is an insertion of the rest (k = d: all at
    the start, k = 0: all at the end); returns k, or None when they are no homology (a replacement of d bases).
    `_departure` and the voted ALT (`molecules._vote_event`) apply the same rule."""
    d, M = len(skipped), mat.upper()
    if not d or len(M) <= d:
        return None
    if M[:d] == skipped:
        return d
    if M[-d:] == skipped:
        return 0
    return next((k for k in range(1, d) if M[:k] == skipped[:k] and M[len(M) - (d - k):] == skipped[k:]), None)


def _overlap_bases(seq: str, q1: int, overlap: str, after: str = "") -> str:
    """The read's own bases of a junction overlap: anchors A and B overlap on the reference by h = len(overlap) bases
    (ref[b..a]), the molecule [..a][material][X2][a+1..] holds the read's copy X2 of them at the start of B
    (query q1 ..), and the insertion written at a is material + X2. Until 2026-11-06 the reference's copy was
    appended instead (M195, part 2): a relative's diverged copy (4-15 sites in 166-218 bp, iso_pair_v1 eco E0039, kpn
    E0019 / E0020, sau E0014) was spelled as the host's, the reads' haplotype carried those sites, and the
    canonical placement then found an "exact" suffix the reads contradict and wrote the record 70-218 bp left of
    every read. X2 ends where B's alignment pairs ref base a with the read, so the overlap is aligned together with
    `after` (the reference bases B continues into, ref[a+1 ..]) and cut where the h-th overlap base is consumed: a
    free-end alignment of the overlap alone cannot tell a mismatch at its last base from a read deletion of that base
    (stress_prophage s3 526378, HOMLEN 6, the body's last base G against the reference's C: the free end chose the
    deletion and the ALT lost a base, 2026-11-06). A read indel inside the window moves the cut, never the bases; an
    exact copy returns the reference's spelling unchanged; without a continuation the end nearest h is taken."""
    h = len(overlap)
    if h <= 0:
        return ""
    after = (after or "").upper()
    window = seq[q1:q1 + h + len(after) + max(10, h // 10)]
    if len(window) < h // 2:
        return overlap
    if window[:h].upper() == overlap:
        return window[:h]
    import edlib
    if after:
        query = overlap + after
        r = edlib.align(query, window.upper(), mode="SHW", task="path")
        if r["editDistance"] >= 0 and r["cigar"]:
            q = t = 0
            for ln, op in re.findall(r"(\d+)([=XIDM])", r["cigar"]):
                ln = int(ln)
                if op in "=XM":
                    if q + ln >= h:
                        return window[:t + (h - q)]
                    q += ln; t += ln
                elif op == "I":                                                  # query (reference) base the read lacks
                    if q + ln >= h:
                        return window[:t]
                    q += ln
                else:                                                            # read base the reference lacks
                    t += ln
            return window[:t]
    r = edlib.align(overlap, window[:h + max(10, h // 10)].upper(), mode="SHW", task="locations")
    if r["editDistance"] < 0 or not r["locations"]:
        return overlap
    end = min((loc[1] for loc in r["locations"]), key=lambda e: (abs(e - (h - 1)), -e))
    return window[:end + 1]


def _departure(path: Path, A: Piece, B: Piece, material: list, ref_fetch, min_size: int) -> Optional[Event]:
    """One departure between consecutive backbone pieces A and B (typing rules in the module docstring)."""
    seq, contig = path.seq, path.contig
    a, b = A.r_en, B.r_st
    d = b - a - 1
    q0, q1 = A.q_en, B.q_st
    m = max(0, q1 - q0)
    mat = seq[q0:q1] if m else ""
    placed_mat = [p for p in material if p.kind == "ref" and p.placed and not p.divergent]
    other = sum(p.qlen for p in material if not (p.kind == "ref" and p.placed and not p.divergent))
    if d < min_size and m < min_size:
        return None
    ev = Event("", 0, 0, jr=a, jl=b, q_st=q0, q_en=q1)
    if m < min_size:                                                        # DEL
        ev.type, ev.start, ev.end = "DEL", a + 1, b - 1
        return ev
    # INV: the material is one placed - strand block covering the gap
    if d >= min_size and len(placed_mat) == 1 and other < REP_MIN:
        P = placed_mat[0]
        if (P.contig == contig and P.strand == -1 and abs(P.r_st - (a + 1)) <= REP_MIN and abs(P.r_en - (b - 1)) <= REP_MIN):
            ev.type, ev.start, ev.end = "INV", a + 1, b - 1
            return ev
    # DUP: the material is one placed + strand copy of the block that ENDS at the departure - [..a][C..a][a+1..] is
    # the haplotype of a tandem duplication of C..a, whatever share of the first copy the read holds before the jump
    # (until 2026-10-06 the read's own anchor A had to cover the copy too, and a read entering the duplication inside
    # its first copy wrote "INS at a of host C..a": stress_circle s1 569470, 39 reads, which canonical placement then
    # slid 1,980 bp into the unit)
    if d < min_size and len(placed_mat) == 1 and other < REP_MIN:
        P = placed_mat[0]
        if P.contig == contig and P.strand == 1 and abs(P.r_en - a) <= REP_MIN and P.r_st < a:
            ev.type, ev.start, ev.end = "DUP", P.r_st, a
            return ev
    if d > 0 and m >= min_size:
        # d < min_size reference bases skipped beside the material: never dropped (2026-10-05: an IS block that took
        # the flank's last base by a 1-base homology left a 1-base gap, and the pure INS spelled a molecule one base
        # short). When the skipped bases are the material's own first (last) d bases they are homology and the
        # insertion moves past them; so they are when the material holds their first k at its start and the other
        # d - k at its end (the two anchors each stopped short of the homology: hostblock_s3 536913, an IS inserted
        # between C and G, read [..536912][C IS G][536915..], was a 2 bp REP the R junction's INS of the same molecule
        # did not match, 2026-10-06); otherwise the departure is a replacement of those d bases.
        skipped = (ref_fetch(contig, a, b - 1) or "").upper()
        k = homology_split(skipped, mat)
        if k is not None:
            a, q0, b, q1, mat, d = a + k, q0 + k, b - (d - k), q1 - (d - k), mat[k:len(mat) - (d - k)], 0
        m = len(mat)
        ev.jr, ev.jl, ev.q_st, ev.q_en = a, b, q0, q1
    if d < min_size and d <= 0:                                             # INS, the overlap bases appended (M55)
        ev.type, ev.start, ev.end = "INS", a, a
        alt = mat
        if d < 0:
            ev.homlen = -d
            alt += _overlap_bases(seq, q1, (ref_fetch(contig, b - 1, a) or "").upper(),      # the read's copy of ref[b..a]
                                  ref_fetch(contig, a, a + OVERLAP_CTX) or "")
        ev.alt, ev.ins_size = alt, len(alt)
    else:                                                                   # REP
        ev.type, ev.start, ev.end = "REP", a + 1, b - 1
        ev.alt, ev.ins_size = mat, len(mat)
    if placed_mat:
        ev.host_derived = True
        ev.source = ";".join(f"{p.contig}:{p.r_st}-{p.r_en}:{'+' if p.strand == 1 else '-'}" for p in placed_mat)
        ev.extras = (placed_mat[0].q_st - q0, q1 - placed_mat[-1].q_en)
    ev.repeat_copies = tuple(p.qlen for p in material if p.kind == "ref" and not p.placed and not p.divergent)
    return ev


def events_from_path(path: Path, ref_fetch, min_size: int = REP_MIN) -> list:
    """The events of a two-sided (or partly anchored) path by ONE convention (module docstring). `ref_fetch(contig,
    start0, end0) -> str` fetches reference bases (0-based half-open). Returns [] for a foreign path or a path
    without a departure; the material beyond a one-sided path's host anchor is its tail, not an event."""
    if not path.pieces or path.anchoring == "foreign":
        return []
    bb = _backbone(path)
    for i in bb:
        path.pieces[i].backbone = True
    if len(bb) < 2:
        return []
    deps = []
    for i, j in zip(bb, bb[1:]):
        ev = _departure(path, path.pieces[i], path.pieces[j], path.pieces[i + 1:j], ref_fetch, min_size)
        if ev is not None:
            deps.append((i, j, ev))
    evs = [d[2] for d in deps] if len(deps) < 2 else _merge_array_departures(path, deps, ref_fetch, min_size)
    return [_place_deletion(path, ev, ref_fetch) for ev in evs]


_PLACE_W = 150


def _place_deletion(path: Path, ev: Event, ref_fetch) -> Event:
    """A deletion's breakpoints from the haplotype's own bases: the junction is slid within +-_PLACE_W and the shift
    whose haplotype ref[..a+t] + ref[b+t..] differs least from the molecule's bases there is taken, the leftmost of
    equals (exact homology: the VCF left-alignment). The aligner's chain ends are no placement: inside a near-identical
    pair of copies flanking a deletion a chain runs through the first copy's mismatches, and the deletion written at
    its end is a haplotype no read carries (543_C 1802318: 9,616 bp, 97 bp copies 46 bp of them exact, written 5 bp
    left of the exact homology and REFINE_INCONSISTENT; the reads' placement 1802370-1811985 in its 46 bp homology)."""
    if ev.type != "DEL" or ev.q_st != ev.q_en or ev.merged > 1:
        return ev
    import edlib
    W = _PLACE_W
    q = ev.q_st
    if q < 2 * W or q + 2 * W > len(path.seq):
        return ev
    a, b = ev.start - 1, ev.end + 1                       # 1-based last kept base before, first after
    if a - 2 * W < 0:
        return ev
    left = (ref_fetch(path.contig, a - 2 * W, a + W) or "").upper()              # ref a-2W+1 .. a+W
    right = (ref_fetch(path.contig, b - 1 - W, b - 1 + 2 * W) or "").upper()      # ref b-W .. b+2W-1
    if len(left) != 3 * W or len(right) != 3 * W:
        return ev
    hap = path.seq[q - 2 * W:q + 2 * W].upper()           # the molecule, fixed; only its spelling moves
    best = None
    for t in range(-W, W + 1):
        cand = left[:2 * W + t] + right[W + t:]
        dist = edlib.align(hap, cand, mode="NW", task="distance")["editDistance"]
        if best is None or dist < best[0]:
            best = (dist, t)
    if best is None or best[1] == 0:
        return ev
    t = best[1]
    ev.start, ev.end, ev.jr, ev.jl = ev.start + t, ev.end + t, ev.jr + t, ev.jl + t
    return ev


def _merge_array_departures(path: Path, deps: list, ref_fetch, min_size: int) -> list:
    """M67's convention: departures separated by array sequence are one net operation. Two consecutive departures
    share a backbone piece S (the spacer); when S is a copy of the material at the band (`_copy_within >= 0.8`) and
    is at most twice the payload, the aligner's decomposition of one expansion into operations is not read
    evidence and the net change between the outer anchors is the claim; across a unique spacer the departures stay
    separate operations of one haplotype."""
    seq = path.seq
    groups = [[deps[0]]]
    for prev, cur in zip(deps, deps[1:]):
        S = path.pieces[prev[1]]
        payload = (prev[2].q_en - prev[2].q_st) + (cur[2].q_en - cur[2].q_st)
        spacer = seq[S.q_st:S.q_en]
        same = (cur[0] == prev[1] and S.qlen <= 2 * max(payload, 1) and payload > 0
                and _copy_within(spacer, seq[prev[2].q_st:prev[2].q_en] + seq[cur[2].q_st:cur[2].q_en]) >= _ARRAY_COPY_ID)
        if same:
            groups[-1].append(cur)
        else:
            groups.append([cur])
    out = []
    for g in groups:
        if len(g) == 1:
            out.append(g[0][2]); continue
        A, B = path.pieces[g[0][0]], path.pieces[g[-1][1]]
        a, b = A.r_en, B.r_st
        d_total = b - a - 1
        m_total = B.q_st - A.q_en
        ins_like = all(e.q_en - e.q_st >= (e.jl - e.jr - 1) for _, _, e in g)
        del_like = all(e.q_en - e.q_st <= (e.jl - e.jr - 1) for _, _, e in g)
        net = m_total - d_total
        ev = Event("", 0, 0, jr=a, jl=b, q_st=A.q_en, q_en=B.q_st, merged=len(g))
        if ins_like and net >= min_size:
            ev.type, ev.start, ev.end = "INS", g[0][2].jr, g[0][2].jr
            ev.alt = "".join(seq[e.q_st:e.q_en] for _, _, e in g)
            ev.ins_size = len(ev.alt)
        elif del_like and -net >= min_size:
            ev.type, ev.start, ev.end = "DEL", g[0][2].jr + 1, g[0][2].jr - net
        else:
            ev.type, ev.start, ev.end = "REP", a + 1, b - 1
            ev.alt = seq[A.q_en:B.q_st]; ev.ins_size = len(ev.alt)
        out.append(ev)
    return out


# ------------------------------------------------------------------------------------------------- placement
def canonical_insertion(ref_fetch, contig: str, pos: int, alt: str) -> tuple:
    """Where an insertion is written: the leftmost position at which the haplotype is the same molecule.
    `pos` = the 1-based base before the insertion; `ref_fetch(contig, start0, end0)`.

    The longest common suffix k of the reference before `pos` and the ALT (no N): "body O after O" is "O body
    before O" (M55's rotation), pos -= k and the ALT rotated by k. Moving an insertion left by k keeps the haplotype
    only when the displaced reference bases EQUAL the ALT's last k; there is no approximate form of that statement.
    M68's band (2026-09-29 to 2026-11-06: while the ALT's last 60 bases matched the 60 reference bases before pos at
    >= 0.8, rotate and move, up to 2 kb) moved an array expansion to its array's start, which is GIAB's convention
    for a VNTR, at the price the DESIGN stated: inside an approximately periodic array the written ALT differs from
    the molecule by the array's unit divergence. The isolate pairs measured the price (M195): an insertion of one
    more 0.85-identity unit (sau SRR19519931 > SRR19519871 INS_8, 1,010 bp, every read at 561117) was written 240 bp
    left of its reads, a haplotype with 47 substitutions against the relative where the reads' has 1; 45 of the 81
    imprecise insertions of the clean grid. The array is context (refine's TANDEM_REPEAT names it at the record),
    not a licence to move. Returns (pos, alt, exact_shift)."""
    alt = alt.upper()
    n = len(alt)
    if n == 0 or pos <= 0:
        return pos, alt, 0
    left = (ref_fetch(contig, max(0, pos - n), pos) or "").upper()
    k = 0
    while k < min(n, len(left)) and left[len(left) - 1 - k] == alt[n - 1 - k] != "N":
        k += 1
    if k:
        alt = alt[n - k:] + alt[:n - k]
        pos -= k
    return pos, alt, k


def canonical_placement(df, ref_fasta: str, ins_fastas=None, extra_seqs=None, out_fasta: Optional[str] = None):
    """Where every printed insertion is written: refine's last placement step (2026-10-05; replaces M68's
    `canonical_insertions`). `canonical_insertion` on the row's ALT: the exact left shift by the common suffix of the
    reference before POS and the ALT (M55: "body O after O" is "O body before O", whatever HOMLEN says). A
    [block][novel] insert has a novel suffix and stays (host-block H5, hostblock_s1 69564, which M68's "the insert
    covers the flank anywhere" probe moved 1.0-1.3 kb into its own block); an expansion of a diverged array stays at
    its reads' placement (M195; until 2026-11-06 M68's 0.8 band walked it to the array's start). The ALT is rotated
    with the move, so POS and ALT describe the reads' haplotype; the rotated ALT goes to `out_fasta` under its own
    identity (`alt_seq`, M07) and `alt_rotated` = 1 tells vcf_out not to rotate again (`_rotate_for_shift` stays for
    older tables). ORIG_POS keeps the reads' placement. Without `out_fasta` POS moves and vcf_out's rotation rebuilds
    the ALT from `exact_shift`."""
    import pysam
    from .refine import _ins_resolver
    from .translocation import alt_from_reference, printed
    if not len(df) or "type" not in df.columns:
        return df
    rows = [i for i in df.index[printed(df)] if str(df.at[i, "type"]) == "INS"]
    if not rows:
        return df
    fa = pysam.FastaFile(ref_fasta)
    refs = set(fa.references)
    ins_of = _ins_resolver(df, ins_fastas, extra_seqs=extra_seqs)
    for col in ("orig_start", "orig_end", "exact_shift", "alt_rotated", "refine_note", "alt_seq"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].astype(object).where(df[col].notna(), "")
    out = open(out_fasta, "w") if out_fasta else None
    fetch = lambda c, a, b: fa.fetch(c, max(a, 0), max(b, 0))
    n_exact = 0
    for i in rows:
        c = str(df.at[i, "contig"])
        if c not in refs:
            continue
        seq = ins_of(i) or alt_from_reference(fa, df.loc[i])
        if not seq:
            continue
        p = int(df.at[i, "start"])
        pos, alt, ex = canonical_insertion(fetch, c, p, seq)
        if pos == p:
            continue
        if not str(df.at[i, "orig_start"]):
            df.at[i, "orig_start"], df.at[i, "orig_end"] = p, p
        df.at[i, "start"] = df.at[i, "end"] = pos
        df.at[i, "exact_shift"] = str(ex)
        if out is not None:
            df.at[i, "alt_seq"] = _seq_id(alt)
            df.at[i, "alt_rotated"] = 1
            out.write(f">{c}:{pos}-{pos} INS ins_size={len(alt)} by=canonical_placement\n{alt}\n")
        note = f"written {p - pos} bp left of the reads' placement: {ex} bp exact (junction homology, the ALT rotated)"
        df.at[i, "refine_note"] = f"{df.at[i, 'refine_note']}; {note}" if str(df.at[i, "refine_note"]) else note
        n_exact += 1
    if out is not None:
        out.close()
    fa.close()
    if n_exact:
        import sys
        print(f"refine: canonical placement moved {n_exact} insertion(s) over junction homology", file=sys.stderr)
    return df


# ------------------------------------------------------------------------------------------------- reads
def split_start_index(a: pysam.AlignedSegment, pairs) -> Optional[int]:
    """Query index (query_sequence coordinates) where this alignment's OWN part of the read begins, under the
    convention of signals.py: the read's left segment is kept whole, the right segment is trimmed by the read bases
    both segments aligned (a junction homology aligned twice). = max(first aligned index, query end of the
    same-contig same-strand SA segment that covers that first index). None when that segment reaches this
    alignment's last aligned base (contained: no junction). Only a segment that maps UPSTREAM on the reference
    counts (reference gap >= -500); the left read segment of a tandem-duplication junction maps downstream and
    overlaps this alignment on the read by the whole duplicated unit, which is not a homology to trim. SA spans
    count S and H clips (full-read coordinates); this record's leading hard clip is subtracted."""
    q0, q_last = pairs[0][0], pairs[-1][0]
    ct = a.cigartuples or []
    hard = ct[0][1] if ct and ct[0][0] == 5 else 0
    j = q0
    if a.has_tag("SA"):
        strand = "-" if a.is_reverse else "+"
        for rname, spos, sstrand, scigar, _mq in _parse_sa(a.get_tag("SA")):
            if rname != a.reference_name or sstrand != strand:
                continue
            s_left, s_ref, s_qry, _ = _cigar_str_spans(scigar)
            if a.reference_start - (spos + s_ref) < -500:
                continue
            s_start, s_end = s_left - hard, s_left + s_qry - hard
            if s_start < q0 < s_end:
                j = max(j, s_end)
    return None if j > q_last else j


def _gap_reading(a: pysam.AlignedSegment, side: str, pairs, fetch, min_mapq: int = 20,
                 sa_min_identity: Optional[float] = None, block_is_repeat=None) -> Optional[tuple]:
    """(gap start in query_sequence, gap end, pieces, the neighbour's adjacent reference base) for the read bases
    between this alignment and the read's adjacent SA segment on `side` (L: before the alignment, R: after it), the
    pieces being `signals.in_place_pieces` of those bases (material coordinates, 1-based reference). None when there
    is no such neighbour, the bases lie under a hard clip, no piece is read, or no reference (`fetch`: contig, start
    0-based, end exclusive) is given. The neighbour is a segment signals.py would pair with this one
    (`signals.junction_sa_segments`: same contig and strand, MAPQ, identity; then the repeat-copy rule,
    `block_is_repeat`, asked only once a piece is read)."""
    if fetch is None or a.query_sequence is None or not pairs:
        return None
    ct = a.cigartuples or []
    hard = ct[0][1] if ct and ct[0][0] == 5 else 0
    q0, q_last = pairs[0][0], pairs[-1][0]
    best = None                                   # the SA segment adjacent to this edge on the read
    for _k, spos, scigar, s_id in junction_sa_segments(a, min_mapq, sa_min_identity):
        s_left, s_ref, s_qry, _ = _cigar_str_spans(scigar)
        s_start, s_end = s_left - hard, s_left + s_qry - hard              # query_sequence coordinates
        if side == "L" and 0 <= s_end < q0 and (best is None or s_end > best[0]):
            best = (s_end, spos + s_ref, s_id, (spos, spos + s_ref))        # (gap start, the neighbour's last base, id, block)
        elif side == "R" and s_start > q_last + 1 and (best is None or s_start < best[0]):
            best = (s_start, spos + 1, s_id, (spos, spos + s_ref))          # (gap end, the neighbour's first base, id, block)
    if best is None:
        return None
    own_id = read_identity(a)
    seq = a.query_sequence
    if side == "L":
        g0, g1 = best[0], q0
        pcs = in_place_pieces(seq[g0:g1], a.reference_name, best[1], a.reference_start + 1, best[2], own_id, fetch,
                              block_is_repeat)
    else:
        if best[0] > len(seq):
            return None
        g0, g1 = q_last + 1, best[0]
        pcs = in_place_pieces(seq[g0:g1], a.reference_name, a.reference_end, best[1], own_id, best[2], fetch,
                              block_is_repeat)
    if not pcs or (block_is_repeat is not None and block_is_repeat(a.reference_name, *best[3])):
        return None                               # the neighbour lies in a repeat copy: signals.py pairs nothing with it
    return g0, g1, pcs, best[1]


def in_place_junction(a: pysam.AlignedSegment, side: str, pairs, fetch, min_mapq: int = 20,
                      sa_min_identity: Optional[float] = None, block_is_repeat=None) -> Optional[tuple]:
    """(query index, reference position) of this alignment's junction at its `side` edge when the read bases next to
    that edge, between it and the read's adjacent SA segment, begin (R) / end (L) with THIS alignment's in-place
    reference continuation (`signals.in_place_pieces`, the reading signals.py and describe use): L -> (the first
    base of the continuation, the first reference base it spells), R -> (the first base after it, the last
    reference base it spells). None when there is no such continuation (`_gap_reading`)."""
    g = _gap_reading(a, side, pairs, fetch, min_mapq, sa_min_identity, block_is_repeat)
    if g is None:
        return None
    g0, g1, pcs, _nb = g
    if side == "L":
        q0, q1, rf, rl = pcs[-1]
        return (g0 + q0, rf) if g0 + q1 == g1 and rl == a.reference_start else None
    q0, q1, rf, rl = pcs[0]
    return (g0 + q1, rl) if q0 == 0 and rf == a.reference_end + 1 else None


def spacer_junctions(a: pysam.AlignedSegment, side: str, pairs, fetch, min_mapq: int = 20,
                     sa_min_identity: Optional[float] = None, block_is_repeat=None) -> list:
    """[(query index, reference position)] of the read's `side` junctions at the reference spacers in the gaps on
    either side of this alignment (`signals.in_place_pieces`): the read re-enters the reference at a spacer's first
    base (L) and leaves it after its last (R), where the departure on that side is an event (REP_MIN reference or
    read bases, `_departure`'s floor; a piece a base or two off a segment is that segment's continuation).
    prophage_s3's cell-8 reads [..401513][421514-421606][422638..] cross the 20 kb deletion's L junction 421514 and
    the IS deletion's R junction 421606 in the 93 read bases between their two segments, which no alignment record
    holds; near_s3's split read crosses the deletion's L junction 877803 at the start of a 285 bp spacer, 1,731 read
    bases before its supplementary begins (its junction there, 878088, is the IS insertion's)."""
    out = []
    for gside in ("L", "R"):
        g = _gap_reading(a, gside, pairs, fetch, min_mapq, sa_min_identity, block_is_repeat)
        if g is None:
            continue
        g0, g1, pcs, nb = g
        left_last, right_first = (nb, a.reference_start + 1) if gside == "L" else (a.reference_end, nb)
        chain = [(0, 0, left_last, left_last)] + list(pcs) + [(g1 - g0, g1 - g0, right_first, right_first)]
        for prev, (q0, q1, rf, rl), nxt in zip(chain, chain[1:], chain[2:]):
            before = max(q0 - prev[1], rf - prev[3] - 1)
            after = max(nxt[0] - q1, nxt[2] - rl - 1)
            if side == "L" and before >= REP_MIN:
                out.append((g0 + q0, rf))
            elif side == "R" and after >= REP_MIN:
                out.append((g0 + q1, rl))
    return out


_MATCH_OPS = (0, 7, 8)          # M, =, X: the operations get_aligned_pairs(matches_only=True) reports
_QUERY_OPS = (0, 1, 4, 7, 8)    # advance the query_sequence index (hard clips do not)
_REF_OPS = (0, 2, 3, 7, 8)      # advance the reference


def _matched_blocks(a: pysam.AlignedSegment) -> list:
    """[(query index, 0-based reference position, length)] of the alignment's matched blocks in CIGAR order: the
    aligned pairs of `get_aligned_pairs(matches_only=True)` are exactly (q + i, r + i) for i < length per block."""
    out = []
    q = r = 0
    for op, ln in a.cigartuples or ():
        if op in _MATCH_OPS:
            if ln:
                out.append((q, r + a.reference_start, ln))
            q += ln; r += ln
        else:
            if op in _QUERY_OPS:
                q += ln
            if op in _REF_OPS:
                r += ln
    return out


def _ref_at_or_after(blocks: list, j: int) -> int:
    """Reference position of the first aligned pair whose query index is >= j (the bisect over the pair list)."""
    for q, r, ln in blocks:
        if j < q + ln:
            return r + max(0, j - q)
    raise IndexError(j)


def junction_query(a: pysam.AlignedSegment, side: str, pos: int, tol: int = CLIP_TOL, pairs=None, fetch=None,
                   gap_rules: Optional[dict] = None) -> Optional[tuple]:
    """(0-based index in query_sequence of the junction, the junction's own reference position with the meaning of
    ``pos``), taken from the READ's own alignment geometry (the discontinuity nearest to pos), never from the
    reported position itself. R -> first read base after the last base aligned before a gap / the alignment end;
    L -> first read base aligned after a gap / at the alignment start. Discontinuities: reference or query jumps
    >= 50 bp between consecutive aligned bases, and the alignment ends when they carry a soft clip or an SA. With
    the reference (`fetch`), read bases between this alignment and its adjacent SA segment that continue this
    alignment in place are its own (`in_place_junction`, with `gap_rules` = its min_mapq / sa_min_identity /
    block_is_repeat): the edge junction moves over them; a reference spacer in place between the two segments
    adds the read's junctions at its ends (`spacer_junctions`)."""
    # The discontinuities of the aligned pairs (matches_only) are read from the CIGAR's matched blocks: consecutive
    # pairs inside one M / = / X block step by (1, 1), so a jump > 50 can only lie between two blocks. Building the
    # per-base pair list and walking it in Python cost ~5 ms per alignment and was 34 % of big-events on stress_cpr
    # (35,782 calls, 2026-10-07 profile); the blocks give the same candidates. `pairs`, when a caller passes it, is
    # the same alignment's pair list and only its two ends are used.
    blocks = _matched_blocks(a)
    if not blocks:
        return None
    pairs = [(blocks[0][0], blocks[0][1]), (blocks[-1][0] + blocks[-1][2] - 1, blocks[-1][1] + blocks[-1][2] - 1)]
    cands = []
    for (qa, ra, la), (q2, r2, _) in zip(blocks, blocks[1:]):
        q1, r1 = qa + la - 1, ra + la - 1
        if r2 - r1 > 50 or q2 - q1 > 50:
            if side == "R":
                cands.append((r1 + 1, q1 + 1))
            else:
                cands.append((r2 + 1, q2))
    ct = a.cigartuples
    if side == "R" and ((ct and ct[-1][0] == 4 and ct[-1][1] >= 50) or a.has_tag("SA")):
        moved = in_place_junction(a, "R", pairs, fetch, **(gap_rules or {}))
        cands.append((moved[1], moved[0]) if moved else (pairs[-1][1] + 1, pairs[-1][0] + 1))
    if side == "L" and ((ct and ct[0][0] == 4 and ct[0][1] >= 50) or a.has_tag("SA")):
        j0 = split_start_index(a, pairs) if a.has_tag("SA") else pairs[0][0]
        moved = in_place_junction(a, "L", pairs, fetch, **(gap_rules or {})) if j0 == pairs[0][0] else None
        if moved:
            cands.append((moved[1], moved[0]))
        elif j0 is not None:
            cands.append((_ref_at_or_after(blocks, j0) + 1, j0))
    if a.has_tag("SA"):
        cands += [(r, q) for q, r in spacer_junctions(a, side, pairs, fetch, **(gap_rules or {}))]
    near = [c for c in cands if abs(c[0] - pos) <= tol]
    if not near:
        return None
    best = min(near, key=lambda c: abs(c[0] - pos))
    return best[1], best[0]


def junction_query_index(a: pysam.AlignedSegment, side: str, pos: int, tol: int = CLIP_TOL, pairs=None, fetch=None,
                         gap_rules: Optional[dict] = None) -> Optional[int]:
    jq = junction_query(a, side, pos, tol, pairs, fetch, gap_rules)
    return None if jq is None else jq[0]


def _window_seq(a: pysam.AlignedSegment) -> str:
    """The read's bases in reference orientation, upper case. On a platform with `confident_q` (ont) a `ConfSeq` that
    carries the mask of the read's own Phred >= confident_q bases (a read stored without qualities stays all
    confident); hifi: the plain str of today (mechanism: DESIGN "Nanopore R10.4.1: read against read over the
    both-confident columns", the allele bar of `bridge._same_allele_uncached`)."""
    seq = a.query_sequence.upper()
    q = platform.active().confident_q
    if not q:
        return seq
    return confseq.ConfSeq.from_quals(seq, a.query_qualities, q)


def read_windows(bam: pysam.AlignmentFile, contig: str, pos: int, side: str, names: Optional[set] = None,
                 flank: int = FLANK, tol: int = CLIP_TOL, with_ref: bool = False, fetch=None,
                 gap_rules: Optional[dict] = None) -> dict:
    """{read name: (sequence in reference orientation, junction index)} for the reads whose own alignment has a
    discontinuity within `tol` of the junction `pos` on `side`: primaries and soft-clipped supplementaries with a
    sequence (not secondary, not hard-clipped), overlapping pos +- flank. One entry per read, the alignment whose
    junction lies nearest to `pos`. `fetch` (the reference) lets `junction_query` read a split gap that continues
    the alignment in place as its own bases. `gap_rules` (`signals.junction_rules`) are the SA rules signals.py
    applied: an alignment its identity rule refuses (`signals.alignment_defines_junction`: primaries and
    primary-elsewhere supplementaries at `read_identity` over their anchored blocks, other supplementaries at their
    SA segment's identity; `fetch` is the reference the anchored identity is measured against) gives no window.

    With `with_ref` each value also carries the alignment's MAPQ: a placement the aligner declares arbitrary (MAPQ <
    min_mapq) is a read of the breakend's molecule but shows no junction here (signals.py's rule A; molecules.py
    `Walker.group`: an allele needs one read placed at its breakend, M72's haplotype-first form).

    With `confident_q` (ont) a read whose junction has an unread flank (`signals.junction_is_read`) gives no window."""
    out: dict = {}
    rules = gap_rules or {}
    for a in bam.fetch(contig, max(0, pos - 1 - flank), pos + flank):
        if a.is_unmapped or a.is_secondary or a.query_sequence is None:
            continue
        if names is not None and a.query_name not in names:
            continue
        ct = a.cigartuples or []
        if ct and (ct[0][0] == 5 or ct[-1][0] == 5):
            continue
        if not alignment_defines_junction(a, rules.get("sa_min_identity"), rules.get("block_is_repeat"), block_seq=fetch):
            continue                   # signals.py's identity rule: such an alignment shows no junction (M122, M174)
        jq = junction_query(a, side, pos, tol, fetch=fetch, gap_rules=gap_rules)
        if jq is None or not alignment_junction_is_read(a, jq[0]):
            continue                   # no junction, or one with an unread flank (DESIGN "A junction needs read flanks")
        prev = out.get(a.query_name)
        if prev is None or abs(jq[1] - pos) < abs(prev[2] - pos):
            out[a.query_name] = (_window_seq(a), jq[0], jq[1], a.mapping_quality)
    if with_ref:
        return out                     # (sequence, junction index, the junction's own reference position, MAPQ)
    return {k: (v[0], v[1]) for k, v in out.items()}


def _abpoa_msa(parts: list) -> list:
    """abpoa's multiple alignment of `parts` in extension mode (-m 2: the start global, free end gaps; -r 1: one
    gapped row per input, in input order, '-' = gap). abpoa is a required binary of env `finddel` (the cluster has no
    pyabpoa wheel): a missing binary, a failed run or rows that are not the inputs raise."""
    import os
    import shutil
    import subprocess
    import tempfile
    exe = shutil.which("abpoa")
    if exe is None:
        raise RuntimeError("abpoa not found on PATH: install it in env finddel (bioconda abpoa) or activate the env")
    PROF["msa"] += 1
    PROF["msa_bases"] += sum(len(p) for p in parts)
    with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as fh:
        for k, s in enumerate(parts):
            fh.write(f">r{k}\n{s}\n")
        path = fh.name
    try:
        res = subprocess.run([exe, "-r", "1", "-m", "2", path], capture_output=True, text=True)
    finally:
        os.unlink(path)
    if res.returncode != 0:
        raise RuntimeError(f"abpoa failed (exit {res.returncode}): {res.stderr.strip()[-500:]}")
    rows = []
    for line in res.stdout.splitlines():
        if line.startswith(">"):
            rows.append([])
        elif rows:
            rows[-1].append(line.strip())
    rows = ["".join(r).upper() for r in rows]
    # abpoa reads U as T and every other base outside ACGT as N
    want = [re.sub("[^ACGT]", "N", p.upper().replace("U", "T")) for p in parts]
    if len(rows) != len(parts) or len({len(r) for r in rows}) != 1 or any(
            r.replace("-", "") != w for r, w in zip(rows, want)):
        raise RuntimeError("abpoa: the multiple alignment does not hold the input sequences row by row")
    return rows


def _side_consensus(parts: list, min_support: int, max_reads: int, cut: Optional[int] = None, rep: Optional[str] = None,
                    ends: Optional[dict] = None, beyond: str = "", bar: Optional[int] = None) -> str:
    """Consensus of same-side sequences that share their first base (the junction) and END where their reads end: one
    abpoa alignment of the `max_reads` longest (`_abpoa_msa`), every column decided by a vote of the parts COVERING
    it. A part covers the columns from the junction to its last base: a gap inside that range is its vote (the read
    lacks the base), the columns past its end are no vote of it (its READ ended there). The consensus runs as far as
    `min_support` parts reach (the last column min_support parts cover). A tie goes to the longest part holding one
    of the tied characters (two parts that disagree: the longer one's base, which the reads cannot decide).

    `cut` / `rep` / `ends` / `beyond` (`junction_window`): the side's junction window, `cut` bases of the extent read's
    part `rep`: the alignment covers the window only and the consensus continues past it with `beyond`, the reference
    spelling of the extent read's bases there (`_window_side`).

    The consensus was abpoa's heaviest column (-a 1), which counts a sequence's END as a vote against the bases beyond
    it: right for an element read end to end, wrong for a junction half that ends where its read ends. It stopped
    where half the parts end (near s2 269928's right half: 2,016 of the 4,150 bp three reads carry), and a second
    consensus of the 2-4 parts reaching further was spliced on, repeatedly, so a read's end decided bases: one 104 bp
    left half moved the stop of circle s2 241973's first consensus (1,816 -> 1,778 bp) and changed every base written
    after it (ALT 2,534 -> 2,527), and cpr s1 17715's right half lost three bases at the splice ~800 bp in, where most
    reads end (ALT 1,027 for 1,030; 2026-10-07). Stated limit of a per-column vote: two equally supported sets of parts
    whose tails are unrelated sequences are laid side by side in the alignment, and both tails can be written."""
    if cut is not None and rep is not None:
        return _window_side(parts, min_support, max_reads, cut, rep, ends or {}, beyond, bar)
    parts = sorted((p.upper() for p in parts if p), key=lambda s: (-len(s), s))[:max_reads]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    k = min(min_support, len(parts))
    parts = _reach_parts(parts, k)
    import shutil
    if shutil.which("abpoa") is None:             # a missing binary raises whether or not the parts were seen before
        raise RuntimeError("abpoa not found on PATH: install it in env finddel (bioconda abpoa) or activate the env")
    key = _consensus_key(parts, k)
    hit = _SIDE_CACHE.get(key)
    if hit is not None:
        return hit
    ckey = _complement_key(parts, k)
    hit = _SIDE_CACHE.get(ckey) if ckey is not None else None
    if hit is not None:
        out = hit.translate(_COMP)
    else:
        PROF["msa_bases_whole"] += sum(len(p) for p in parts)
        out = _whole_side_vote(parts, k)
    if len(_SIDE_CACHE) >= _SIDE_CACHE_MAX:
        _SIDE_CACHE.clear()
    _SIDE_CACHE[key] = out
    return out


def _reach_parts(parts: list, k: int) -> list:
    """The parts of a whole-side alignment cut to the reach of the vote (DESIGN "Whole-side alignments: parts cut to
    the reach of the vote"). `parts` = the selected parts, longest first; `k` = min(min_support, len(parts)). The vote
    (`_side_vote`) stops at the end of the k-th longest part, so the bases of the longer parts past it are aligned and
    never voted, while abpoa's memory grows with the product of the two longest parts. On a profile with `long_tails`
    every part longer than len(parts[k - 1]) + slack is cut to that many first bases (parts run outward from the
    junction: the cut removes the far end); slack = max(REP_MIN, 5 % of the k-th part). Any other profile: the same
    list object. Both callers (`_side_consensus`, `_consensus_jobs`) use it, so their memo keys agree."""
    if not platform.active().long_tails or len(parts) < 2:
        return parts
    base = len(parts[k - 1])
    cap = base + max(REP_MIN, base // 20)
    if len(parts[0]) <= cap:
        return parts
    return [p[:cap] for p in parts]


def _whole_side_vote(parts: list, k: int) -> str:
    """The consensus of a whole side from its parts (`_side_consensus`, `_consensus_jobs`): chunk by chunk on a
    profile with `long_tails` when the longest part is longer than one chunk plus its slack, else one alignment."""
    if platform.active().long_tails and len(parts[0]) > FLANK + max(REP_MIN, FLANK // 20):
        return _chunked_side_vote(parts, k)
    return _side_vote(_abpoa_msa(parts), k)


def _chunked_side_vote(parts: list, k: int) -> str:
    """`_side_vote(_abpoa_msa(parts), k)` computed in chunks (DESIGN "Whole sides are aligned in chunks"). `parts` =
    the selected parts, longest first (sorted by (-length, sequence)), `k` = min(min_support, len(parts)). abpoa's
    memory grows with the product of the two longest parts (two 67 kb Nanopore parts: 45 GB); the parts are reads of
    one molecule from the junction outward, so their offsets drift only by their indel errors and consecutive
    chunks keep them in step. Each step aligns the next W + slack bases of every part with bases left (W = FLANK,
    slack = max(REP_MIN, W // 20) as in `_reach_parts`, the slack keeps abpoa's free end gaps from placing a cut
    row's last bases inside the voted columns), votes up to the column of the W-th base of the extent row (the part
    with the most bases left, the first of equals; `_window_vote`) and advances every part by its bases up to that
    column. A step stops the side when fewer than k parts cover the extent column (the single vote's end: the last
    column k parts cover), and the side ends before the next step when fewer than k parts have bases left (a column
    past the cut can only be covered by parts that have bases past it). The last chunk (the extent row holds at most
    W + slack bases) is a plain `_side_vote` of the rests. The row order stays the parts' order (the tie rule of the
    vote gives a tie to the longest part), every step decides by equality, counts and lengths, so the result is
    complement-equivariant as the single alignment's is (`_complement_key`)."""
    w = FLANK
    slack = max(REP_MIN, w // 20)
    left = list(parts)                              # the parts' rests, in the parts' order (consumed bases dropped)
    out = []
    while True:
        live = [p for p in left if p]
        if len(live) < k:
            break
        if len(live) == 1:                          # k == 1: the vote of a single row is its bases
            out.append(live[0])
            break
        r = max(range(len(live)), key=lambda j: (len(live[j]), -j))
        if len(live[r]) <= w + slack:
            out.append(_side_vote(_abpoa_msa(live), k))
            break
        rows = _abpoa_msa([p[:w + slack] for p in live])
        cons, reached = _window_vote(rows, k, r, w)
        out.append(cons)
        if not reached:
            break
        last = _extent_column(rows[r], w)
        left = [p[sum(1 for c in row[:last + 1] if c != "-"):] for p, row in zip(live, rows)]
    return "".join(out)


def _window_vote_parts(parts: list, k: int, r: int, cut: int) -> tuple:
    """`_window_vote(_abpoa_msa(parts), k, r, cut)` of a junction window's cut parts (`_window_job`), chunk by chunk on
    a profile with `long_tails` when the longest part is longer than one chunk plus slack."""
    if platform.active().long_tails and max(len(p) for p in parts) > FLANK + max(REP_MIN, FLANK // 20):
        return _chunked_window_vote(parts, k, r, cut)
    return _window_vote(_abpoa_msa(parts), k, r, cut)


def _chunked_window_vote(parts: list, k: int, r: int, cut: int) -> tuple:
    """`_window_vote(_abpoa_msa(parts), k, r, cut)` computed in chunks (DESIGN "Junction windows too"): (the consensus
    up to the column of the extent row's `cut`-th base, whether k parts cover that column). A junction window is as
    long as the material before the placed block it ends in, and a part whose window end was not located is aligned
    whole, so a window job can hold two 30 kb+ parts. As `_chunked_side_vote`, with the extent row `r` (the part
    index in `parts`, tracked as parts run out) as the stepping row: `need` = min(cut, len(parts[r])) bases of it must
    be voted. A step aligns the next W + slack bases of every part with bases left (original order), votes up to the
    column of the extent row's min(need left, W)-th base and advances every part by its bases up to that column. A step
    whose extent column fewer than k parts cover ends the window with (consensus so far, False), as does a window with
    fewer than k parts holding bases (a column past the cut is covered only by parts with bases past it). When the
    extent row has at most W + slack bases left the last step aligns the rests and votes up to its `need`-th base: the
    other parts are capped at len(extent rest) + slack (bases past the voted column are never voted; a part without a
    located window end would bring its whole tail), the extent row keeps its few bases past `cut` (`_window_job`: no
    part ends AT the window's end). Equality, counts, lengths and the row order only: complement-equivariant."""
    w = FLANK
    slack = max(REP_MIN, w // 20)
    left = list(parts)
    need = min(cut, len(parts[r]))
    out = []
    while True:
        idx = [i for i, p in enumerate(left) if p]
        if len(idx) < k:
            return "".join(out), False
        live = [left[i] for i in idx]
        rn = idx.index(r)
        if len(live) == 1:                          # k == 1: the vote of one row is its bases
            out.append(live[0][:need])
            return "".join(out), True
        lr = len(live[rn])
        if lr <= w + slack:
            step, capn = need, lr + slack
        else:
            step, capn = min(need, w), w + slack
        rows = _abpoa_msa([p if j == rn else p[:capn] for j, p in enumerate(live)] if lr <= w + slack
                          else [p[:capn] for p in live])
        cons, reached = _window_vote(rows, k, rn, step)
        out.append(cons)
        if not reached:
            return "".join(out), False
        need -= step
        if need <= 0:
            return "".join(out), True
        last = _extent_column(rows[rn], step)
        for i, row in zip(idx, rows):
            left[i] = left[i][sum(1 for c in row[:last + 1] if c != "-"):]


def _window_job(parts: list, min_support: int, max_reads: int, cut: int, rep: str, ends: dict) -> Optional[tuple]:
    """The alignment `_window_side` runs: (memo key, cut parts in input order, k, row of the extent read `rep`, the
    k-th longest whole part's length) or None when no alignment is needed (fewer than two parts). The parts are the
    `max_reads` longest WHOLE parts, the longest first (the selection and the tie rule's order without a window; the
    extent read is one of them, `junction_window`). Every part is cut at its `ends` entry (keyed by the part's index in
    `parts`: the base of that read where the extent read's window ends, plus the reads' error budget, `_window_end`),
    the extent read too (its own window end, `cut`, plus its budget; `cut` without an entry); a part without an entry
    (its read does not hold the window's end) is aligned whole. No part ends AT the window's end: abpoa's free end
    gaps (-m 2) place the last bases of a row anywhere past the other rows, and the window's last column is read
    from the extent row (`_window_vote`): an extent row cut exactly at `cut` had its last two bases placed four
    columns past every other part, so no second part covered the window's last column, the side stopped at the
    window and its reference continuation was never written (near s2 1021641: the left side of a 2,000 bp
    deletion, 500 bases that are a repeat copy, placed at 653112 instead of 1021142; the deletion became a
    REP_PAIR of two one-sided alleles, P1 fix 2026-10-08)."""
    named = sorted(((p.upper(), i) for i, p in enumerate(parts) if p), key=lambda t: (-len(t[0]), t[0]))
    rep_u = rep.upper()
    sel = named[:max_reads]
    r = next((k for k, (p, _) in enumerate(sel) if p == rep_u), None)
    if r is None:
        raise ValueError("_window_job: the extent read is not among the aligned parts")
    if len(sel) < 2:
        return None
    k = min(min_support, len(sel))
    lk = len(sel[k - 1][0])                         # where min_support whole parts reach (the extent without a window)
    cut_parts = [(p[:max(cut, ends.get(i) or cut)] if j == r else (p[:ends[i]] if ends.get(i) is not None else p))
                 for j, (p, i) in enumerate(sel)]
    key = ("window", r, cut) + _consensus_key(cut_parts, k)
    return key, cut_parts, k, r, lk


def _window_vote(rows: list, k: int, r: int, cut: int) -> tuple:
    """The vote of `_side_vote` over the columns up to the extent read's (row `r`) last WINDOW base (its `cut`-th
    base; the row holds a few bases more, `_window_job`), and whether min_support parts cover that column (the
    window's consensus reaches the window's end)."""
    return _side_vote(rows, k, last=_extent_column(rows[r], cut))


def _extent_column(row: str, cut: int) -> int:
    """The column of the `cut`-th base of the gapped `row` (its last base when it holds fewer)."""
    import numpy as np
    a = np.frombuffer(row.encode(), dtype=np.uint8)
    nz = np.flatnonzero(a != ord("-"))
    return int(nz[min(cut, len(nz)) - 1])


def _window_side(parts: list, min_support: int, max_reads: int, cut: int, rep: str, ends: dict, beyond: str,
                 bar: Optional[int] = None) -> str:
    """A junction side built over its window (`junction_window`, 2026-10-08): the parts cut to the window are aligned
    and voted as `_side_consensus` votes whole parts, up to the extent read's last window base; past it the consensus
    is `beyond`, the reference spelling of the extent read's bases in its host block, as far as min_support whole parts
    reach (the extent the side has without a window), written only when min_support cut parts reach the window's end
    AND the vote ends with the window's last bases (else the vote stops where it stopped with whole parts).

    `beyond` continues the EXTENT READ from its window's end, so it is joined only to a vote that ends where that
    read's window ends: its last `_SPLIT_FLANK` bases, the marker `junction_window` placed `beyond` by, within `bar`
    edits at the vote's end (`_halves`: `_window_end`'s bar). Parts covering the last column are no proof of it: two
    reads of one allele whose junctions `_common_split` placed 1,261 bases apart (grid main_af1.0_d30_s1, 740342 R,
    inside a 60 bp x 60 array) gave abpoa parts that do not share their first base, the vote over the window was one
    base, and the 2,990 reference bases past the extent read's window were appended to it: a molecule no read
    carries, written as two 2-read PASS BNDs. Without the window the same vote collapses to 4 bases and the allele is
    no molecule; with the check the side is the vote, as there."""
    job = _window_job(parts, min_support, max_reads, cut, rep, ends)
    rep_u = rep.upper()
    if job is None:
        return rep_u
    key, cut_parts, k, r, lk = job
    import shutil
    if shutil.which("abpoa") is None:
        raise RuntimeError("abpoa not found on PATH: install it in env finddel (bioconda abpoa) or activate the env")
    hit = _SIDE_CACHE.get(key)
    if hit is None:
        ckey = _complement_window_key(cut_parts, k, r, cut)
        chit = _SIDE_CACHE.get(ckey) if ckey is not None else None
        if chit is not None:
            hit = (chit[0].translate(_COMP), chit[1])
        else:
            hit = _window_vote_parts(cut_parts, k, r, cut)
        if len(_SIDE_CACHE) >= _SIDE_CACHE_MAX:
            _SIDE_CACHE.clear()
        _SIDE_CACHE[key] = hit
    cons, reached = hit
    if not reached or not beyond:
        return cons
    marker = rep_u[max(0, cut - _SPLIT_FLANK):cut][::-1]
    import edlib
    k = bar if bar is not None else int(0.02 * len(marker)) + 1
    ok = edlib.align(marker, cons[::-1], mode="SHW", task="distance", k=k)["editDistance"] >= 0
    return cons + beyond if ok else cons


# The side consensus is a pure function of its sorted, truncated parts and k, and the same parts recur: an insertion's
# R and L breakends hold the same CIGAR / split reads' windows, an allele is described again after _split_landing,
# neighbouring groups share reads (P2, 2026-10-07: grid_v4 main_af0.5_d30_s1 computed 0ed1126e2859 twice). One abpoa
# MSA of 9 x 12 kb parts costs seconds; the key is a digest of the parts (keys hold no sequence).
_SIDE_CACHE: dict = {}
_SIDE_CACHE_MAX = 20000


def _consensus_key(parts: list, k: int) -> tuple:
    import hashlib
    h = hashlib.blake2b(digest_size=20)
    for p in parts:
        h.update(len(p).to_bytes(8, "little"))
        h.update(p.encode())
    return (k, len(parts), h.digest())


# The two junctions of an inversion hold the same reads, each in the orientation of its alignment there: a read's
# window at one junction is the reverse complement of its window at the other, so one side's parts there are the
# COMPLEMENTS (not reversed: a left half is read from the junction outward) of the other side's parts here (fp
# d30_events INV 703454-708451, 2026-10-08: 4 of the group's 8 MSAs, 21 s of abpoa on 9-20 kb parts). The side
# consensus is complement-equivariant: abpoa scores every base pair by equality alone (one match and one mismatch
# score, N its own symbol, `_abpoa_msa` maps any other code to N), so complementing every input complements every
# row, and `_side_vote` decides by vote counts and row order alone. The input order must be the same, which the sort
# by (-length, sequence) guarantees only when complementing does not reorder equal-length parts: checked, else no
# reuse. Parts holding a base outside ACGTN are never reused (their N mapping would not commute).
_COMP = str.maketrans("ACGTN", "TGCAN")
_NOT_ACGTN = str.maketrans("", "", "ACGTN")


def _complement_key(parts: list, k: int) -> Optional[tuple]:
    """The memo key of the complemented parts when their consensus is the complement of this one's, else None."""
    if any(p.translate(_NOT_ACGTN) for p in parts):
        return None
    comp = [p.translate(_COMP) for p in parts]
    for a, b in zip(comp, comp[1:]):
        if len(a) == len(b) and a > b:            # complementing reordered two equal-length parts
            return None
    return _consensus_key(comp, k)


def _complement_window_key(cut_parts: list, k: int, r: int, cut: int) -> Optional[tuple]:
    """`_complement_key` of a junction-window alignment (`_window_job`): the memo key of the complemented cut parts in
    the SAME order with the same extent row `r` and k. The window's vote is complement-equivariant as the whole
    side's is (`_window_vote` adds only the column of the extent row's `cut`-th base, a property of the gaps), and an
    entry under this key was computed from exactly those complemented parts in this order, so its consensus
    complemented is this one's. Window keys carry the prefix ("window", r, cut): a whole-part entry is never read for a
    window or the reverse."""
    if any(p.translate(_NOT_ACGTN) for p in cut_parts):
        return None
    return ("window", r, cut) + _consensus_key([p.translate(_COMP) for p in cut_parts], k)


def _side_vote(rows: list, k: int, last: Optional[int] = None):
    """The per-column vote of `_side_consensus` over abpoa's gapped rows (module docstring of _side_consensus). With
    `last` (a junction window, `_window_vote`): the vote stops at column `last` too, and the result is (consensus,
    whether min_support parts cover column `last`)."""
    import numpy as np
    a = np.frombuffer("".join(rows).encode(), dtype=np.uint8).reshape(len(rows), -1)
    n = len(rows)
    gap = ord("-")
    ends = np.array([int(np.flatnonzero(r != gap)[-1]) for r in a])
    stop = int(np.sort(ends)[::-1][k - 1])                  # the last column k parts cover
    reached = last is not None and stop >= last
    if last is not None:
        stop = min(stop, last)
    a = a[:, :stop + 1]
    cover = np.arange(stop + 1)[None, :] <= ends[:, None]
    best = np.full(stop + 1, -1, dtype=np.int64)
    pick = np.full(stop + 1, gap, dtype=np.uint8)
    for sym in np.unique(a):
        held = (a == sym) & cover
        votes = held.sum(axis=0)
        first = np.where(votes > 0, held.argmax(axis=0), n)  # the longest covering part holding sym
        key = votes * (n + 1) + (n - first)
        win = key > best
        best[win] = key[win]
        pick[win] = sym
    out = bytes(pick[pick != gap]).decode()
    return out if last is None else (out, reached)


_SPLIT_FLANK = 500        # bases of each read on each side of its junction located in the representative


def material_vote(seq: str, q_st: int, q_en: int, windows: dict, flank: int = _SPLIT_FLANK) -> str:
    """The material seq[q_st:q_en] of one event (the bases between its host anchors on the haplotype `seq`) voted by
    EVERY read of `windows` ({read: (sequence, junction index)} or {read: [such windows]}, reference orientation; a
    read's longest window), all placed on ONE coordinate frame: the material and `flank` bases of the haplotype on
    each side. Each read is aligned once to the frame (minimap2 map-hifi: the longest forward non-secondary alignment
    crossing one of the event's junctions) and covers the frame columns from its alignment's first to its last
    column. Every column is decided by the reads covering it - a base, or a deletion where the read's alignment skips
    the column - and every gap between two covered columns by the inserted strings of the reads covering both sides
    of it (the empty string where a read inserts nothing). A tie goes to the read with the most aligned bases holding
    one of the tied choices (F5's rule for a side consensus); a column or gap no read covers keeps the frame's base
    (nothing). The material is the voted columns of seq[q_st:q_en] with the gaps beside them, both junction gaps
    included (bases between a host anchor and the material are material).

    A haplotype's consensus is the vote of ONE breakend allele's reads, each half anchored at its own junction and
    voted only by the reads reaching that far: the end of an insertion far from the allele's junction is decided by
    the few of its reads crossing all of it, never by the clips of the other junction that hold those bases; and a
    one-sided allele closed by a crossing read is that ONE read's sequence. Which allele wrote the ALT was a count of
    reads (cpr_s1 110557, circle_s3 175005, near_s1 57214: one read more at the other junction flipped it,
    2026-10-07). With every read placed on one frame the ALT does not depend on which junction holds a read more.

    The frame's own coordinates are the vote's, not a multiple alignment of the reads: abpoa's memory grows with the
    product of the lengths (a 30 kb frame of 40 parts: 12 GB), and its minimizer seeding (-S) misplaces whole blocks
    of a frame holding a tandem copy of its own flank (hostblock H5: 1,786 bp of material voted to 3,314). Stated
    limit: a frame whose copy number of a tandem unit differs from every read's by two or more units, or by one unit
    of tens of bases carrying read errors (the exact equivalence of placements then stops), keeps its count."""
    import numpy as np
    seq = seq.upper()
    lo, hi = max(0, q_st - flank), min(len(seq), q_en + flank)
    frame = seq[lo:hi]
    if not frame or q_en <= q_st or not windows:
        return seq[q_st:q_en]
    idx = mappy.Aligner(seq=frame, preset=platform.active().map_preset, n_threads=1)
    marks = (q_st - lo, q_en - lo)                      # the event's junctions on the frame
    parts = []
    for n in sorted(windows):
        ws = windows[n] if isinstance(windows[n], list) else [windows[n]]
        ws = [w for w in ws if w and w[0]]
        if not ws:
            continue
        s = max(ws, key=lambda w: len(w[0]))[0].upper()
        hits = [h for h in idx.map(s) if h.strand == 1 and h.is_primary and h.q_en > h.q_st]
        if not hits:
            continue
        # one vote per read: its alignment across one of the EVENT's junctions on the frame (the reads voting are the
        # event's own, each crossing one of them: haplotype.event_reads), the longest of those. A read holds other
        # copies of an element too (an IS hotspot), each a forward primary chain on the material: a part per chain
        # gave four reads with three subfamily copies each 16 votes, 12 of them the subfamily's, and the subfamily
        # wrote every column where it differs; nor is the read's own junction index the event's when the read was
        # fetched at another event of the molecule (a compound path, a view joined from another group)
        hits = [h for h in hits if any(h.r_st < m < h.r_en for m in marks)]
        if not hits:
            continue                                    # it reaches the frame only beside the event: no vote on it
        h = min(hits, key=lambda h: (-(h.q_en - h.q_st), h.q_st))
        parts.append((h.q_en - h.q_st, n, s, h))
    if not parts:
        return seq[q_st:q_en]
    parts.sort(key=lambda t: (-t[0], t[1]))            # rank 0 = most aligned bases: the tie rule
    L, n_parts = len(frame), len(parts)
    fcode = np.array([_VOTE_CODE.get(c, 4) for c in frame], dtype=np.int64)
    votes = np.zeros((6, L), dtype=np.int64)
    first = np.full((6, L), n_parts, dtype=np.int64)    # best-ranked read holding the choice
    spans = []
    for rank, (_, _, s, h) in enumerate(parts):
        own, gaps = _read_on_frame(s, h, fcode, marks)
        cols = np.arange(h.r_st, h.r_en)
        v = own != 4                                    # an N is no vote
        np.add.at(votes, (own[v], cols[v]), 1)
        first[own[v], cols[v]] = np.minimum(first[own[v], cols[v]], rank)
        spans.append((h.r_st, h.r_en, gaps, rank))
    key = np.where(votes > 0, votes * (n_parts + 1) + (n_parts - first), -1)
    best = key.argmax(axis=0)
    covered = votes.sum(axis=0) > 0
    ins_at = {}
    for g in sorted({g for _, _, gaps, _ in spans for g in gaps}):
        # every read covering both sides of the gap votes: an insertion is written when more of them insert something
        # than nothing (a tie to the best-ranked read), its string the most frequent of the inserted ones - one string
        # per read, so reads of one insertion that differ by an error do not split the vote against nothing
        have = [(gaps[g], rank) for r_st, r_en, gaps, rank in spans if r_st < g < r_en and g in gaps]
        none = [rank for r_st, r_en, gaps, rank in spans if r_st < g < r_en and g not in gaps]
        if not have or (len(have), -min(r for _, r in have)) <= (len(none), -min(none, default=n_parts)):
            continue
        tally: dict = {}
        for t, r in have:
            c = tally.setdefault(t, [0, n_parts])
            c[0] += 1
            c[1] = min(c[1], r)
        ins_at[g] = max(tally.items(), key=lambda kv: (kv[1][0], -kv[1][1]))[0]
    out = []
    for k in range(marks[0], marks[1] + 1):
        out.append(ins_at.get(k, ""))
        if k < marks[1]:
            c = "ACGTN-"[best[k]] if covered[k] else frame[k]
            if c != "-":
                out.append(c)
    return "".join(out)


_VOTE_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}           # 4 = N (abstains), 5 = deletion


def _read_on_frame(s: str, h, fcode, marks: tuple) -> tuple:
    """One read's alignment `h` on the frame as votes: (codes of the columns h.r_st..h.r_en - 1: 0-3 a base, 4 N, 5
    deleted; {gap: inserted string}, gap g between columns g - 1 and g). Each indel is written at ONE placement among
    the equivalent ones the read's own bases allow: the leftmost (the VCF convention), or at the event's left junction
    `marks[0]` when it can sit there - inside a tandem array the aligner writes one read's extra unit at any of the
    copies (a 30 bp unit: 12 reads at 11 offsets, every gap then outvoted by the reads inserting nothing there), and
    beside a junction homology it writes the event's first or last bases into the host flank, where the material
    (gaps marks[0]..marks[1]) never sees them."""
    import numpy as np
    r_st, r_en = h.r_st, h.r_en
    own = np.full(r_en - r_st, 5, dtype=np.int64)
    gaps: dict = {}
    col, q = r_st, h.q_st
    for ln, op in h.cigar:
        if op == 0:
            own[col - r_st:col - r_st + ln] = [_VOTE_CODE.get(c, 4) for c in s[q:q + ln]]
            col += ln; q += ln
        elif op == 1:
            if r_st < col < r_en:
                gaps[col] = s[q:q + ln]
            q += ln
        elif op == 2:
            col += ln
        else:
            raise ValueError(f"material_vote: unexpected CIGAR operation {op} in a map-hifi alignment")
    base = lambda k: int(own[k - r_st]) if r_st <= k < r_en and own[k - r_st] < 4 else -1
    # insertions: leftmost placement, or the left junction when the insertion reaches it
    for g in sorted(gaps):
        t = gaps.pop(g)
        if not t or any(c not in _VOTE_CODE for c in t):
            gaps[g] = t
            continue
        gl, tl = g, t
        while gl - 1 > r_st and gl - 1 not in gaps and base(gl - 1) == _VOTE_CODE[tl[-1]]:
            tl = tl[-1] + tl[:-1]; gl -= 1
        if gl < marks[0]:
            gr, tr = gl, tl
            while gr < marks[0] and gr + 1 < r_en and gr + 1 not in gaps and base(gr) == _VOTE_CODE[tr[0]]:
                tr = tr[1:] + tr[0]; gr += 1
            if gr == marks[0]:
                gl, tl = gr, tr
        gaps[gl] = tl
    # deletions: each run of deleted columns, the same rule
    k = r_st
    while k < r_en:
        if own[k - r_st] != 5:
            k += 1
            continue
        d0 = k
        while k < r_en and own[k - r_st] == 5:
            k += 1
        d1 = k
        if d0 == r_st or d1 == r_en or any(d0 <= g <= d1 for g in gaps):
            continue

        def step_left(d0, d1):
            x = base(d0 - 1)
            if d0 - 1 > r_st and x >= 0 and x == fcode[d1 - 1] and d0 - 1 not in gaps:
                own[d1 - 1 - r_st], own[d0 - 1 - r_st] = x, 5
                return True
            return False

        def step_right(d0, d1):
            y = base(d1)
            if d1 + 1 < r_en and y >= 0 and y == fcode[d0] and d1 + 1 not in gaps:
                own[d0 - r_st], own[d1 - r_st] = y, 5
                return True
            return False
        while step_left(d0, d1):
            d0 -= 1; d1 -= 1
        if d0 < marks[0]:
            save = own.copy()
            e0, e1 = d0, d1
            while e0 < marks[0] and step_right(e0, e1):
                e0 += 1; e1 += 1
            if e0 == marks[0]:
                d1 = e1
            else:
                own[:] = save
        k = max(k, d1)
    return own, gaps


def junction_held(w: tuple, left: int = _SPLIT_FLANK, right: int = _SPLIT_FLANK) -> tuple:
    """The bases a window (sequence, junction index) holds left and right of its junction, up to `left` / `right`."""
    s, j = w
    return min(j, left), min(len(s) - j, right)


def junction_representative(reads: dict, left: int = _SPLIT_FLANK, right: int = _SPLIT_FLANK) -> str:
    """The read against which the other reads of one junction are placed: the one holding the most bases on BOTH
    sides of its junction within (left, right) - the larger of its two held sides' minimum, then their sum, then the
    whole window, then the name. The longest WHOLE window is no such read: 543_C INS_6's longest (5,572 bp) holds
    106 bases of the insert, and every other read's 500 + 500 bp junction segment was placed in a read lacking 394
    of its bases (2026-10-06)."""
    return min(reads, key=lambda n: junction_rank(n, reads[n], left, right))


def junction_rank(name: str, w: tuple, left: int = _SPLIT_FLANK, right: int = _SPLIT_FLANK) -> tuple:
    """Sort key of `junction_representative`: most bases held on both sides first."""
    a, b = junction_held(w, left, right)
    return (-min(a, b), -(a + b), -len(w[0]), name)


def shared_segment(w: tuple, wr: tuple, left: int = _SPLIT_FLANK, right: int = _SPLIT_FLANK) -> tuple:
    """The part of window `w` around its junction that the representative window `wr` can hold: up to `left` bases
    before the junction and `right` after it, each side cut to what BOTH windows hold. Returns (segment, offset of
    the junction in it). A segment compared with bases the representative does not have costs one edit per missing
    base, and a wrong placement elsewhere then wins (543_C INS_6, prophage s3 857900)."""
    s, j = w
    rs, rj = wr
    a = min(left, j, rj)
    b = min(right, len(s) - j, len(rs) - rj)
    return s[j - a:j + b], a


def _common_split(reads: dict, ident: Optional[dict] = None, identity: float = 0.98) -> dict:
    """Every read of one allele cut at the SAME base of the molecule: the representative (`junction_representative`:
    the read holding the most bases on both sides of the junction) keeps its junction index, every other read's
    junction segment - over the bases both reads hold (`shared_segment`) - is located in it (edlib HW, path, within
    the two reads' own error budget `bridge.error_budget` at their identity, `ident` or `identity`) and the read is
    cut at the base that maps onto the representative's junction (`_segment_offset_at`). Reads of one molecule clip at different bases
    inside a junction homology (a CIGAR deletion left-aligned, a split read 10 bases further: 2026-10-05, tie of 3 + 3
    reads in a 10 bp homology), and halves cut at different bases put the homology into the consensus twice: a
    9,990 bp deletion of a 10,000 bp molecule no read carries. A read whose segment does not place keeps its own
    index. The representative was the longest whole window and the bar half the segment: 543_C INS_6's longest read
    holds 106 bases of the insert, the true placement of a 500 + 500 bp segment cost the 394 missing bases and a
    wrong one 3.7 kb upstream 385, so 13 of 16 reads were cut at their ends and the insert's consensus was 106 bp
    (2026-10-06).
    A segment's placement names the cut only when it is the segment's ONLY placement in the representative within
    the budget: another placement more than REP_MIN (the junction noise) from the best one is a copy of the segment,
    and a copy names no position (round 12 / 13). A read whose segment fits two places, or whose cut falls outside
    the read (it does not hold the representative's junction base), cannot be cut at that base and is left out of
    the consensus (it stays a read of the allele, judged by `event_reads` on the haplotype): kept at its own index,
    its halves would be cut at another base of the molecule. fp d100_none 1000382 (2026-10-08): inside a 150 bp x 60
    array a 500 + 500 bp segment of array fits the representative at every whole-unit shift; read noise chose one 11
    units away, the cut landed at -826 and was clamped to 0, and the consensus became a 7,106 bp array expansion that
    neither read carries, described as a one-sided junction. Two narrower rules failed on grid main_af0.5_d30_s1's
    300 bp deletion in a 60 bp x 60 array, whose reads write their junctions at different units: placing the segment
    only within REP_MIN of the representative's own junction left sim3161 (its segment reaches the unique flank: one
    placement, 66 bp off) at its own index, and keeping an ambiguous read at its own index left sim1619 one unit off
    sim2114 and wrote a 242 bp deletion no read carries."""
    import edlib
    from .bridge import error_budget
    if len(reads) < 2:
        return reads
    ident = ident or {}
    top = junction_representative(reads)
    rep, rj = reads[top]
    rep_u = rep.upper()
    out = {top: (rep, rj)}
    for n in sorted(reads):
        if n == top:
            continue
        s, j = reads[n]
        seg, want = shared_segment((s, j), (rep, rj))
        seg = seg.upper()
        if not seg:
            out[n] = (s, j); continue
        rid = min(ident.get(n) or identity, ident.get(top) or identity)
        k = int(error_budget(len(seg), rid, reads=2)) + 1
        al = edlib.align(seg, rep_u, mode="HW", task="path", k=k)
        if al["editDistance"] < 0 or not al["locations"]:
            out[n] = (s, j); continue
        if _second_placement(seg, rep_u, al["locations"][0][0], k, al["cigar"]):
            continue                                   # a copy of the segment names no cut: not in the consensus
        t = al["locations"][0][0]                      # target offset of seg[0]
        nj = j - want + _segment_offset_at(al["cigar"], t, rj)
        if 0 <= nj <= len(s):                          # a cut outside the read: it does not hold the junction base
            out[n] = (s, nj)
    return out


def _segment_offset_at(cigar: str, t0: int, rj: int) -> int:
    """The offset in a segment of the base its placement aligns to target offset `rj` (edlib path `cigar`, the
    segment's first base at target offset `t0`): the segment is cut before that base. `_common_split`'s cut: the
    read base that maps onto the representative's junction. Target bases the segment lacks at `rj` (D) name the one
    segment point they fall on; segment bases the target lacks at `rj` (I) go behind the cut; a junction outside the
    placement is counted on from its nearer end, base for base.
    M214 (2026-12-04): the cut was the other way round - the target offset of the read's OWN junction base, and the
    read's cut moved by its distance to `rj` counted in TARGET bases. The two counts differ by every base the path
    inserts or deletes between the two junctions: the README example's representative (BB001 648963, sim2897) holds a
    1-base insertion error right behind its junction, eight reads clipped one base later were moved two bases and cut
    one base before the molecule's junction, and the allele's tail began with a host base (a 25,001 bp insertion for
    25,000)."""
    if rj < t0:
        return rj - t0
    q, t = 0, t0
    for ln, op in re.findall(r"(\d+)([=XID])", cigar):
        ln = int(ln)
        if op in "=X":
            if t + ln > rj:
                return q + (rj - t)
            q += ln; t += ln
        elif op == "I":                                # bases of the segment absent from the target, at target t
            if t == rj:
                return q
            q += ln
        else:                                          # D: bases of the target absent from the segment
            if t + ln > rj:
                return q
            t += ln
    return q + (rj - t)


def _second_placement(seg: str, target: str, t0: int, k: int, cigar: str) -> bool:
    """`seg` (placed in `target` at offset t0 within k edits, edlib path `cigar`) has another placement within k edits
    on another diagonal: the segment lies in a repeat of the target (a tandem array whose period is shorter than the
    segment, a second copy) and its best placement names no position. The best placement itself, its first or last
    SEGMENT bases left unaligned, costs one edit per such base, so a search window that cuts more than k of its
    segment bases cannot hold it: the windows end where the best placement aligns its last D = max(k, REP_MIN) + 1
    segment bases / begin where it aligns segment base D (read off the path), and anything they hold within k edits
    lies at least D bases off the best diagonal (shifts of at most REP_MIN are junction noise, shifts between REP_MIN
    and k are not resolved). The windows were D TARGET bases (M143, 2026-10-09): a base the target holds and the
    segment lacks (the representative's own 1-base insertion error) inside the first D target bases left only D - 1 = k
    segment bases in the cut, and the SAME placement on the same diagonal passed at exactly k edits - a false copy at a
    unique junction (21_C 2173759: all three reads left out, the consensus ran on the representative alone)."""
    import edlib
    d = max(k, REP_MIN) + 1
    at = []                                        # at[q]: target offset where the path aligns segment base q
    t = t0
    for ln, op in re.findall(r"(\d+)([=XID])", cigar):
        ln = int(ln)
        if op == "D":                              # bases of the target absent from seg
            t += ln
        elif op == "I":                            # bases of seg absent from the target
            at.extend([t] * ln)
        else:
            at.extend(range(t, t + ln)); t += ln
    at.append(t)                                   # one past the placement
    n = len(seg)
    # a segment no longer than d: the windows lie wholly outside the placement, the rest of the cut in target bases
    end = at[n - d] if n > d else t0 - (d - n)
    first = at[d] if n > d else t + (d - n)
    if end >= n - k and edlib.align(seg, target[:end], mode="HW", task="distance", k=k)["editDistance"] >= 0:
        return True
    return (len(target) - first >= n - k
            and edlib.align(seg, target[first:], mode="HW", task="distance", k=k)["editDistance"] >= 0)


# CPU slots for the abpoa MSAs of one breakend group run side by side (prefetch_consensus): a semaphore shared by the
# big-events workers of one run (molecules._groups_in_workers sets it), None = one MSA at a time.
_MSA_SLOTS = None
# the most helper threads one group can use: the run's slots minus the one its own process holds (threads - 1); more
# helpers than that could never hold a slot and would only poll the semaphore
_MSA_HELPERS = 0


def prefetch_consensus(read_sets: list, min_support: int = 2, max_reads: int = 30, ident: Optional[dict] = None,
                       identity: float = 0.98, windows: Optional[list] = None) -> None:
    """Run the abpoa MSAs that `consensus_at` would run for each of `read_sets` ({name: (sequence, junction index)};
    `windows[i]` = the junction window `consensus_at` gets for read_sets[i], or None) side by side and leave their side
    consensuses in the memo, so the consensus_at calls that follow find them.
    Nothing is returned and nothing else changes: the values are those consensus_at computes (one function,
    `_side_vote` of `_abpoa_msa`). The calling process runs the MSAs one after another on its own slot; up to
    min(len(MSAs) - 1, `_MSA_HELPERS`) helper threads join it, each only while it holds one of the run's free CPU
    slots (`_MSA_SLOTS`), so a group never waits on a slot and the run never holds more MSAs than slots (nor starts
    more helper threads than it has free slots, `_MSA_HELPERS` = threads - 1): a heavy group of a busy pool
    runs as before, the same group at the end of the run, when the other workers are idle, uses their slots."""
    import threading
    slots = _MSA_SLOTS
    if slots is None:
        return
    jobs: dict = {}
    for i, reads in enumerate(read_sets):
        if len(reads) < 2:
            continue
        for key, ckey, parts, run in _consensus_jobs(reads, min_support, max_reads, ident, identity,
                                                    windows[i] if windows is not None else None):
            if key in _SIDE_CACHE or key in jobs:
                continue
            if ckey is not None and (ckey in _SIDE_CACHE or ckey in jobs):
                continue                           # _side_consensus / _window_side derive it from its complement
            jobs[key] = (parts, run)
    if len(jobs) < 2:
        return
    import shutil
    if shutil.which("abpoa") is None:
        raise RuntimeError("abpoa not found on PATH: install it in env finddel (bioconda abpoa) or activate the env")
    queue = sorted(jobs.items(), key=lambda kv: -sum(len(x) for x in kv[1][0]))     # the longest first
    lock = threading.Lock()
    done: dict = {}
    errors: list = []

    def consume() -> None:
        while not errors:
            with lock:
                if not queue:
                    return
                key, (parts, run) = queue.pop(0)
            try:
                if getattr(run, "whole_side", False):
                    PROF["msa_bases_whole"] += sum(len(p) for p in parts)
                    done[key] = run(parts)
                elif getattr(run, "from_parts", False):
                    done[key] = run(parts)
                else:
                    done[key] = run(_abpoa_msa(parts))
            except BaseException as e:         # re-raised in the calling thread
                errors.append(e)
                return

    def helper() -> None:
        while queue and not errors:
            if slots.acquire(timeout=0.2):
                try:
                    consume()
                finally:
                    slots.release()
                return

    helpers = [threading.Thread(target=helper, daemon=True) for _ in range(min(len(jobs) - 1, _MSA_HELPERS))]
    for t in helpers:
        t.start()
    consume()
    for t in helpers:
        t.join()
    if errors:
        raise errors[0]
    for key, out in done.items():
        if len(_SIDE_CACHE) >= _SIDE_CACHE_MAX:
            _SIDE_CACHE.clear()
        _SIDE_CACHE[key] = out


def _halves(reads: dict, ident: Optional[dict], identity: float, window: Optional[tuple]) -> tuple:
    """consensus_at's two sides: (left parts reversed, right parts, per side (cut, the extent read's part, ends,
    beyond) or None). `window` = `junction_window`'s, each cut counted from that read's junction as `_common_split`
    places it; `ends` = {part index: bases of that part the alignment takes} (`_window_end`), the extent read's
    own entry included (its window end located in itself: `cut` plus its error budget, `_window_job`); `bar` = the
    edits `_window_side` allows between the vote's end and the extent read's last window bases."""
    reads = _common_split(reads, ident, identity)
    names = list(reads)
    lefts = [reads[n][0][:reads[n][1]][::-1] for n in names]
    rights = [reads[n][0][reads[n][1]:] for n in names]
    cuts = [None, None]
    if window is not None:
        ident = ident or {}
        for side, (e, cut, beyond, half) in enumerate(((*window[0:3], lefts), (*window[3:6], rights))):
            if cut is None or e not in reads:
                continue
            t = names.index(e)
            rid = ident.get(e) or identity
            ends = {i: _window_end(half[t], cut, half[i], min(ident.get(n) or identity, rid), identity)
                    for i, n in enumerate(names) if half[i]}
            from .bridge import error_budget
            seg_len = min(cut, _SPLIT_FLANK)
            bar = int((1 - identity) * seg_len) + int(error_budget(seg_len, rid, reads=2)) + 1
            cuts[side] = (cut, half[t], ends, beyond, bar)
    return lefts, rights, cuts


def _window_end(ext: str, cut: int, part: str, read_identity: float, identity: float,
                seg_len: int = _SPLIT_FLANK) -> Optional[int]:
    """How many bases of `part` (one read's side, from its junction) cover the extent read's window `ext[:cut]`: the
    window's last `seg_len` bases (host of the placed block it ends in, `junction_window`) located in the part (edlib
    HW within the allele bar, `_far_sides_agree`'s: (1 - identity) of the segment plus the two reads' error budget),
    the placement nearest the window's own length, plus that error budget so the part covers every column of the
    window. None when the part does not hold that segment: the part is aligned whole. A read's junction is where
    `_common_split` places it, and a read whose junction segment did not place keeps its own index (fp d100_none
    1001282: one of two reads placed 819 bases away inside a tandem array); counting the window's length from that
    junction would hand abpoa two parts that do not overlap, and the side would stop at the window."""
    hit = _locate_window_end(ext, cut, part, read_identity, identity, seg_len)
    if hit is None:
        return None
    end, eb = hit
    return min(len(part), end + eb)


def _locate_window_end(ext: str, cut: int, part: str, read_identity: float, identity: float,
                       seg_len: int = _SPLIT_FLANK) -> Optional[tuple]:
    """`_window_end`'s placement: (the base of `part` where the extent read's window ends, the two reads' error
    budget over the segment + 1) or None."""
    import edlib
    from .bridge import error_budget
    seg = ext[max(0, cut - seg_len):cut].upper()
    if not seg:
        return None
    eb = int(error_budget(len(seg), read_identity, reads=2)) + 1
    k = int((1 - identity) * len(seg)) + eb
    al = edlib.align(seg, part.upper(), mode="HW", task="locations", k=k)
    if al["editDistance"] < 0 or not al["locations"]:
        return None
    end = min((e for _, e in al["locations"]), key=lambda e: (abs(e + 1 - cut), e)) + 1
    return end, eb


def _window_run(k: int, r: int, cut: int):
    """The batch job of a junction window: a function of the cut PARTS (`_window_vote_parts`)."""
    run = lambda parts: _window_vote_parts(parts, k, r, cut)
    run.from_parts = True
    return run


def _consensus_jobs(reads: dict, min_support: int, max_reads: int, ident: Optional[dict], identity: float,
                    window: Optional[tuple]) -> list:
    """The abpoa alignments consensus_at runs for `reads` (and `window`): [(memo key, the key of the complemented
    parts whose consensus complemented is this one's or None, parts, function of the rows; of the PARTS for a whole side)]."""
    lefts, rights, cuts = _halves(reads, ident, identity, window)
    out = []
    for half, cw in ((lefts, cuts[0]), (rights, cuts[1])):
        if cw is not None:
            job = _window_job(half, min_support, max_reads, *cw[:3])
            if job is not None:
                key, parts, k, r, _ = job
                cut = cw[0]
                out.append((key, _complement_window_key(parts, k, r, cut), parts,
                            _window_run(k, r, cut)))
            continue
        parts = sorted((x.upper() for x in half if x), key=lambda x: (-len(x), x))[:max_reads]
        if len(parts) < 2:
            continue
        k = min(min_support, len(parts))
        parts = _reach_parts(parts, k)
        run = lambda parts, k=k: _whole_side_vote(parts, k)     # a function of the PARTS (the chunks align themselves)
        run.whole_side = True                   # the profile's "MSA over whole halves" (no junction window)
        out.append((_consensus_key(parts, k), _complement_key(parts, k), parts, run))
    return out

def _placed_block(p: Piece, contig: str) -> bool:
    """A uniquely placed block of the contig, either strand (`junction_window`)."""
    return p.kind == "ref" and p.placed and not p.divergent and p.contig == contig


def junction_window(reads: dict, contig: str, ref_index, pos: int, side: str, min_support: int = 2,
                    max_reads: int = 30, ident: Optional[dict] = None, identity: float = 0.98,
                    host: int = _SPLIT_FLANK) -> Optional[tuple]:
    """The junction window of one allele's consensus (2026-10-08): (left extent read, left cut, left beyond, right
    extent read, right cut, right beyond); a cut is the number of that read's bases from its junction that the side's
    alignment covers (None = the whole side), `beyond` the side's bases past the window, outward from the junction.
    A side's EXTENT read is the part reaching as far as min_support of the side's aligned parts reach (the k-th
    longest of the `max_reads` longest, `_side_consensus`'s selection): the side's consensus ends at its end with or
    without a window. It is described once against the reference (as `_common_split` places it); its OUTERMOST piece
    on the side, when it is a uniquely placed block of the contig, is host the molecule continues in (an insertion's
    re-entry, a deletion's landing, the near side's flank), and the window ends `host` bases into it (the junction
    segment `_common_split` places the reads by, the frame flank of `material_vote`), or one such segment further out
    each time its last `host` bases occur twice on the extent read's side (`_marks_once`: the other reads are cut
    where they hold those bases, which must mark one place). Everything between the junction
    and that block - the departure, the material, host between two events of one molecule - is inside the window.
    Past the window the side is the REFERENCE of that block, from the base where the window ends (located by the
    window's last `host` bases, `_ref_beyond`) for as many bases as the extent read holds there, with the differences
    a strict majority of the side's reads carry against it applied (`_vote_beyond`, 2026-10-12): the block is host
    the reference holds, one read's own errors there are no evidence of anything and no other read votes them out
    (a one-sided row whose tail runs through placed host writes that tail as its seed and ALT), and a VERSION the
    reads share (a relative strain's flank, the population's majority spelling) is what the whole-half vote would
    have written there. The block may lie on either strand: the windows of an inversion's
    junctions hold reads oriented by the segment, whose host flank is the contig's minus strand (fp d30_events
    703453 L). An outermost piece that is material, a repeat copy or a divergent relative's block, or a window end
    the block does not hold, leaves the whole side in the alignment. `pos` = the breakend's junction index (0-based):
    the hint and the expected host junction of the description."""
    if len(reads) < 2:
        return None
    rs = _common_split(reads, ident, identity)
    paths: dict = {}
    out = [None] * 6
    for k_side, sd in enumerate(("L", "R")):
        half = {n: (sq[:j][::-1] if sd == "L" else sq[j:]).upper() for n, (sq, j) in rs.items()}
        sel = sorted((n for n in half if half[n]), key=lambda n: (-len(half[n]), half[n]))[:max_reads]
        PROF["window_sides"] += 1
        if len(sel) < 2:
            PROF["window_refused_parts"] += 1
            continue
        e = sel[min(min_support, len(sel)) - 1]
        sq, j = rs[e]
        if e not in paths:
            paths[e] = describe(sq, contig, ref_index, hint_lo=pos + 1, hint_hi=pos + 1,
                                expect_r=pos if side == "R" else None, expect_l=pos + 1 if side == "L" else None,
                                jc=j, side=side)
        p = paths[e]
        if not p.pieces:
            PROF["window_refused_block"] += 1
            continue
        pc = p.pieces[0] if sd == "L" else p.pieces[-1]
        stub = False
        if len(p.pieces) > 1 and pc.kind == "novel" and pc.qlen < REP_MIN and platform.active().ragged_ends:
            # the read's ragged end (DESIGN "Nanopore R10.4.1: ragged read ends and the junction window"): an
            # unplaced stretch below describe's smallest piece names no material; the outermost piece is the one before
            pc = p.pieces[1] if sd == "L" else p.pieces[-2]
            stub = True
        if not _placed_block(pc, contig):
            PROF["window_refused_block"] += 1
            continue
        if sd == "L":
            cut = j - (min(pc.q_en, j) - host)
        else:
            cut = max(pc.q_st, j) + host - j
        # the window's end is marked in every other read by the extent read's last `host` window bases: they must
        # occur once on the extent read's side, else the window ends one segment further out (`_marks_once`)
        rid = (ident or {}).get(e) or identity
        while cut < len(half[e]) and not _marks_once(half[e], cut, host, rid, identity):
            cut += host
        if cut >= len(half[e]):
            PROF["window_refused_marks"] += 1
            continue
        q = j - cut if sd == "L" else j + cut            # L: the window's first base; R: one past its last base
        if (sd == "L" and q < pc.q_st) or (sd == "R" and q > pc.q_en):
            PROF["window_refused_marks"] += 1
            continue
        beyond = _ref_beyond(sq, q, sd, pc, ref_index, host, identity, stub)
        if beyond is None:
            PROF["window_refused_beyond"] += 1
            continue
        voted = _vote_beyond(half, sel, e, cut, beyond, ident or {}, identity, host)
        if voted != beyond:
            PROF["window_voted"] += 1
        PROF["window_windowed"] += 1
        out[3 * k_side:3 * k_side + 3] = [e, cut, voted]
    if out[1] is None and out[4] is None:
        return None
    return tuple(out)


def _vote_beyond(half: dict, sel: list, e: str, cut: int, beyond: str, ident: dict, identity: float,
                 host: int) -> str:
    """What the side's vote writes past the window (`junction_window`): the reference `beyond` with every difference
    a strict majority of the side's reads carry against it applied (P1 fix 4, 2026-10-09, decided whether the
    reference IS the vote and aligned the whole side otherwise; since 2026-10-12 the vote itself is written, so the
    side keeps its window).

    **The mechanism this removes (ladder/reports/SR_bigevents_profile.md).** On a contig mapped non-competitively the
    relatives' reads are primaries, every shared junction's window holds them, and at their flanks a strict majority
    carries the relative's version: the side fell back to abpoa over whole read halves (up to 12 x 20 kb, 24 GB,
    seconds each), and those sides were 95 % of big-events' time (kpn_mix F2 at 0.995: 113 of 260 sides, 20.4 of
    21.7 Mb of MSA bases). The fallback existed so that the reference is never written where no junction read carries
    it; applying the majority differences to the reference writes what the reads carry, by the vote's own rule, and
    costs the alignments this function already made.

    P1 writes the reference past the window on one claim: the reads there vote the reference, each read differing
    from it by its own errors, which no other read shares and which the vote drops. A uniquely placed block (identity
    >= COPY_ID) is not that claim: at 0.98 it is another VERSION of the source sequence (a relative strain's copy,
    108_C 876112 / 2141594: the junction reads' tails 46 / 62 edits from the reference and 0-2 from each other), or
    the reference spells the population's minority version (108_C 3254820: 30 of 39 spanning reads carry 10-11
    differences in 300 bases); P1 wrote the reference, a sequence no junction read carries. Neither is visible in one
    read: a read's alignment identity to the contig already holds such a version's divergence (2141594's reads are
    0.985-0.99 to 108_C), and the extent read within its own error budget (`bridge.error_budget` at that identity)
    passed its 62 edits, 3254820's 12 too. Nor in two: sequencing errors coincide in homopolymers (stress_near s2
    950909: two reads of one cell both lack one G of a GGG the cell has), and with tens of reads per side some pair
    always shares one.

    So the vote is taken by its own rule, with the reference as the alignment: every read of the side (`sel`, the
    `max_reads` longest parts) that holds the extent read's window end (`_locate_window_end`) is aligned from there to
    the reference (edlib HW: its first `bar` bases skipped and the target's start free, so the window end's placement
    error is no difference), and a difference (reference position, edit) is the vote's when a strict majority of the
    reads covering that position carry it (`_side_vote`: a column is voted by the parts covering it). A tie keeps the
    reference: P1's rule past the window (one read's base against another's is no evidence; the whole halves' vote
    gave it to the longer read), and so does a difference only one read carries. The voted differences are applied
    to the reference (a substitution or a deletion per reference position, the better supported when two compete; an
    insertion before a position); fewer than two reads holding the window's end leave the reference as it is. The
    first and last `bar` bases of `beyond` are outside every alignment and stay the reference."""
    import edlib
    from .bridge import error_budget
    rid_e = ident.get(e) or identity
    seg = min(cut, host)
    bar = int((1 - identity) * seg) + int(error_budget(seg, rid_e, reads=2)) + 1
    ref = beyond.upper()
    cover: list = []
    diffs: dict = {}
    for n in sel:
        if n == e:
            w = cut
        else:
            hit = _locate_window_end(half[e], cut, half[n], min(ident.get(n) or identity, rid_e), identity, host)
            if hit is None:
                continue
            w = hit[0]
        q = half[n][w + bar:w + len(ref) - bar]
        if len(q) < bar:
            continue
        al = edlib.align(q, ref, mode="HW", task="path")
        if al["editDistance"] < 0 or not al["locations"]:
            continue
        t = al["locations"][0][0]
        t0 = t
        qi = 0
        num = 0
        for ch in al["cigar"]:
            if ch.isdigit():
                num = num * 10 + ord(ch) - 48
                continue
            if ch in "=M":
                t += num
                qi += num
            elif ch == "X":
                for x in range(num):
                    diffs.setdefault((t + x, "X", q[qi + x]), []).append(n)
                t += num
                qi += num
            elif ch == "I":                 # query bases the reference lacks, before reference position t
                diffs.setdefault((t, "I", q[qi:qi + num]), []).append(n)
                qi += num
            elif ch == "D":                 # reference bases the query lacks
                diffs.setdefault((t, "D", num), []).append(n)
                t += num
            num = 0
        cover.append((t0, t))
    if len(cover) < 2:
        return beyond
    subs: dict = {}                    # reference position -> ("X", base, carriers) or ("D", length, carriers)
    ins: dict = {}                     # reference position -> (inserted bases, carriers), placed before that base
    for (pos, op, payload), carriers in diffs.items():
        if len(carriers) < 2:
            continue
        covering = sum(1 for a, b in cover if a < pos < b or (a <= pos < b and op != "I"))
        if 2 * len(carriers) <= covering:
            continue
        n = len(carriers)
        if op == "I":
            if pos not in ins or n > ins[pos][1]:
                ins[pos] = (payload, n)
        elif pos not in subs or n > subs[pos][2]:
            subs[pos] = (op, payload, n)
    if not subs and not ins:
        return beyond
    out: list = []
    t, L = 0, len(ref)
    while t < L:
        if t in ins:
            out.append(ins[t][0])
        sub = subs.get(t)
        if sub is None:
            out.append(ref[t]); t += 1
        elif sub[0] == "X":
            out.append(sub[1]); t += 1
        else:
            t += sub[1]                # a deletion of the reference bases t .. t + length - 1
    if L in ins:
        out.append(ins[L][0])
    return "".join(out)


def _marks_once(part: str, cut: int, seg_len: int, read_identity: float, identity: float) -> bool:
    """Whether the last `seg_len` window bases of `part` (`part[:cut]`, one read's side from its junction) mark one
    place on that side within `_window_end`'s bar: no placement of them shifted by more than the bar's k bases, to
    either side and overlapping themselves or not. The segment is searched in the side cut k + 1 bases short of its
    own end (left shifts) and in the side from k + 1 bases past its own start (right shifts): its own placement
    there costs k + 1 edits, so only another one is found. `_window_end` cuts every other read where IT holds those
    bases, `_ref_beyond` continues with the reference where they lie, and edlib reports only the minimum-edit
    placements: on a side holding them twice each read's own errors decide where it is cut.
    - hostblock s1 69564 L (2026-10-08): the window ended 500 bases into the host block whose last 1,700 bases the
      insertion duplicates (H5), 11 of 12 reads were cut 1,690 bases early at the copy's end, no second part reached
      the window's end and the side stopped at 1,200 bases: a 689 bp insertion allele beside the 2,390 bp one.
    - Inside a tandem array the 500 bases, shifted by whole units, overlap their own placement: a first version that
      searched them with their own interval masked found no other placement there and passed them as a marker.
    """
    import edlib
    from .bridge import error_budget
    lo = max(0, cut - seg_len)
    seg = part[lo:cut].upper()
    if not seg:
        return False
    eb = int(error_budget(len(seg), read_identity, reads=2)) + 1
    k = int((1 - identity) * len(seg)) + eb
    h = k + 1
    for t in (part[:max(0, cut - h)], part[lo + h:]):
        if len(t) + k >= len(seg) and edlib.align(seg, t.upper(), mode="HW", task="distance", k=k)["editDistance"] >= 0:
            return False
    return True


def _ref_beyond(sq: str, q: int, sd: str, pc: Piece, ref_index, host: int, identity: float,
                stub: bool = False) -> Optional[str]:
    """The reference spelling of the read's bases past the window boundary `q` (L: sq[:q], R: sq[q:]) inside its
    outermost placed block `pc`, outward from the junction (L reversed). The boundary's reference base is found by
    locating the window's `host` bases next to it (they lie in the block) in the reference around the block edge that
    faces the junction (edlib HW within the allele bar plus one read's error budget; the placement nearest that edge's
    estimate, so a tandem array's equal copies a unit away are not taken). None when they do not place. `stub`: the
    read's terminal unplaced stretch was skipped (`junction_window`), so the bases past `q` that the reference
    replaces are the block's (q - pc.q_st / pc.q_en - q), not the read's; without it (always on HiFi) the count is the
    read's, as before."""
    import edlib
    from .bridge import error_budget
    seg = (sq[q:q + host] if sd == "L" else sq[q - host:q]).upper()
    n = q if sd == "L" else len(sq) - q
    if stub:
        n = q - pc.q_st if sd == "L" else pc.q_en - q
    if not seg or n <= 0:
        return None
    clen = ref_index.contig_length(pc.contig) if hasattr(ref_index, "contig_length") else None
    if pc.strand == 1:
        query = seg
        # 0-based reference coordinate of the boundary (R: one past the window's last base; L: the window's first)
        est = (pc.r_st - 1) + (q - pc.q_st) if sd == "R" else pc.r_en - (pc.q_en - q)
    else:
        query = revcomp(seg)
        est = pc.r_en - (q - pc.q_st) if sd == "R" else (pc.r_st - 1) + (pc.q_en - q)
    k = int((1 - identity) * len(seg)) + int(error_budget(len(seg), identity, reads=1)) + 1
    pad = k + REP_MIN
    w0 = max(0, est - len(seg) - pad)
    w1 = est + len(seg) + pad
    if clen is not None:
        w1 = min(w1, clen)
    win = ref_index.block_seq(pc.contig, w0, w1)
    if not win:
        return None
    al = edlib.align(query, win.upper(), mode="HW", task="locations", k=k)
    if al["editDistance"] < 0 or not al["locations"]:
        return None
    # the boundary on the reference: + strand R -> the segment's end, L -> its start; - strand the opposite ends
    take_end = (pc.strand == 1) == (sd == "R")
    cands = [w0 + (e + 1 if take_end else st) for st, e in al["locations"]]
    b = min(cands, key=lambda x: (abs(x - est), x))
    if pc.strand == 1:
        out = ref_index.block_seq(pc.contig, b, b + n) if sd == "R" else ref_index.block_seq(pc.contig, max(0, b - n), b)
        if out is None:
            return None
        out = out.upper()
        return out if sd == "R" else out[::-1]
    out = ref_index.block_seq(pc.contig, max(0, b - n), b) if sd == "R" else ref_index.block_seq(pc.contig, b, b + n)
    if out is None:
        return None
    out = revcomp(out.upper())
    return out if sd == "R" else out[::-1]


def consensus_at(reads: dict, min_support: int = 2, max_reads: int = 30, ident: Optional[dict] = None,
                 identity: float = 0.98, window: Optional[tuple] = None) -> tuple:
    """The haplotype of one junction allele from {name: (sequence in reference orientation, junction index)}: the
    left halves (reversed, so that they share the junction as a prefix) and the right halves each through the
    extension-mode consensus, joined at the junction (`_common_split`; `ident` = read identities, `identity` for a
    read without one). `window` (`junction_window`): each side's alignment covers its junction window only, the
    extent read's bases beyond it (`_window_side`). Returns (sequence, junction index in it). Deterministic: reads
    enter longest first."""
    lefts, rights, cuts = _halves(reads, ident, identity, window)
    lc = _side_consensus(lefts, min_support, max_reads, *(cuts[0] or ()))[::-1]
    rc_ = _side_consensus(rights, min_support, max_reads, *(cuts[1] or ()))
    return lc + rc_, len(lc)


# --------------------------------------------------------------------------------------------- crossing
def _cigar_ops(cigar: str):
    n = 0
    for ch in cigar:
        if ch.isdigit():
            n = n * 10 + ord(ch) - 48
        else:
            yield n, ch
            n = 0


def crosses(t_st: int, t_en: int, cigar: str, j: int, margin: int = MARGIN, large: int = LARGE,
            margin_r: Optional[int] = None) -> bool:
    """The placement covers j - margin .. j + margin_r (margin_r = margin unless given) and the alignment holds fewer
    than `large` inserted + deleted bases inside that window (the audit's rule; the SUM of the indel bases, because
    edlib scatters one gap over several runs). The one definition of a read crossing a junction: the junction graph
    (finddel/graph.py) fits reads to its walks with it, `event_reads` attributes a molecule's reads to its events."""
    mr = margin if margin_r is None else margin_r
    if t_st > j - margin or t_en < j + mr:
        return False
    pos, indel = t_st, 0
    for n, op in _cigar_ops(cigar):
        if op in "=XM":
            pos += n
        elif op == "D":                    # target bases the query lacks
            lo, hi = max(pos, j - margin), min(pos + n, j + mr)
            indel += max(0, hi - lo)
            pos += n
        elif op == "I":                    # query bases the target lacks, at target position pos
            if j - margin <= pos <= j + mr:
                indel += n
        if pos > j + mr:
            break
    return indel < large


def meeting_reads(placed: dict, o_st: int, o_en: int, margin: int = MARGIN, large: int = LARGE) -> int:
    """M147: how many reads cross the meeting window [o_st, o_en) of two walks on their joined haplotype - the
    minimum, over the window's bases, of the reads crossing that base by `crosses` (MARGIN placed bases on each side,
    fewer than LARGE indel bases there). `placed` = {read: [(t_st, t_en, cigar, ...)]} (`place_reads`' form). The
    walks may have met at any base of their overlap and the joined sequence there rests on whatever reads hold it, so
    the weakest base decides; the count is a read depth and does not depend on where single-read walk steps happened
    to end (the overlap's length does: 543_C INS_6, 1,514 bp in one arm and 421 bp in another for one haplotype). An
    empty window is its one base o_st."""
    import numpy as np
    hi = max(o_en, o_st + 1)
    base = o_st - margin
    n = hi + margin - base + 1
    count = np.zeros(hi - o_st, dtype=np.int32)
    js = np.arange(o_st, hi)
    for hits in placed.values():
        any_ = np.zeros(hi - o_st, dtype=bool)
        for h in hits:
            t_st, t_en, cigar = h[0], h[1], h[2]
            ok = (t_st <= js - margin) & (t_en >= js + margin)
            if not ok.any():
                continue
            dels = np.zeros(n + 1, dtype=np.int64)
            ins = np.zeros(n + 1, dtype=np.int64)
            pos = t_st
            for ln, op in _cigar_ops(cigar):
                if op in "=XM":
                    pos += ln
                elif op == "D":
                    a, b = max(pos, base), min(pos + ln, base + n)
                    if b > a:
                        dels[a - base: b - base] += 1
                    pos += ln
                elif op == "I":
                    if base <= pos < base + n:
                        ins[pos - base] += ln
                if pos > hi + margin:
                    break
            cd = np.concatenate(([0], np.cumsum(dels)))      # cd[k] = deleted bases at positions < base + k
            ci = np.concatenate(([0], np.cumsum(ins)))
            k = js - base                                     # j's offset; its window is k - margin .. k + margin
            indel = (cd[k + margin] - cd[k - margin]) + (ci[k + margin + 1] - ci[k - margin])
            any_ |= ok & (indel < large)
        count += any_
    return int(count.min()) if len(count) else 0


def event_marks(ev: Event) -> tuple:
    """(left, right) haplotype positions of an event's junctions, where the molecule leaves the reference and where
    it returns (`Event.q_st` / `q_en`, its material between them). A deletion's two reference junctions are ONE point
    on the haplotype; an insertion, a replacement or an inversion has one at each end of its material; a tandem
    duplication's junction is its back-jump at the start of the copy (the copy's end is followed by the next
    reference base: the reference itself there)."""
    if ev.type == "DUP" or ev.q_en <= ev.q_st:
        return ev.q_st, ev.q_st
    return ev.q_st, ev.q_en


def place_reads(seq: str, windows: dict) -> dict:
    """{read: [(t_st, t_en, cigar, off_start, off_end)]}: every forward primary / supplementary alignment of each
    read's window(s) on the haplotype `seq` (minimap2 map-hifi with the haplotype as the target; windows and
    haplotypes are both in reference orientation). `windows` = {read: (sequence, junction index)} or {read: [such
    windows]}. `off_start` / `off_end`: the read's unaligned bases before / after the alignment are at least as many
    as the haplotype holds beyond it - the read runs off the haplotype's end there (a consensus's last bases are its
    least supported, and the aligner clips a few end bases that differ). A read that leaves the haplotype and comes
    back (an event the haplotype lacks) is two pieces, neither crossing the place where the read and the haplotype
    disagree; a read the haplotype does not hold is placed nowhere."""
    out: dict = {}
    if not seq or not windows:
        return out
    L = len(seq)
    idx = mappy.Aligner(seq=seq.upper(), preset=platform.active().map_preset, n_threads=1)
    for n, ws in windows.items():
        hits = []
        for w in (ws if isinstance(ws, list) else [ws]):
            if not w or not w[0]:
                continue
            q = w[0].upper()
            hits += [(h.r_st, h.r_en, h.cigar_str, h.q_st >= h.r_st, len(q) - h.q_en >= L - h.r_en)
                     for h in idx.map(q) if h.strand == 1 and h.is_primary]
        out[n] = hits
    return out


FIT_IDENTITY = 0.98      # M217: a read lies on a molecule at finddel map's BAM cutoff (the identity every read of the BAM
                         # has on its own host); the walks' recruitment bar (0.99) refuses reads for their own noise
MATERIAL_MIN = 300       # M157's shared-material bar (`extend.shared_material`): a read holding this much of a row's
                         # material (or all of a shorter one) is a read of that material
MOLECULE_FLANK = 20000   # host flank put on each side of a molecule whose reads are tested end to end (longer than a read)


def reads_on_molecule(reads: dict, molecule: str, materials=(), min_identity: float = FIT_IDENTITY,
                      edge: int = LARGE) -> tuple:
    """M217 (2026-12-05): which reads lie on `molecule` end to end. A read fits when one primary alignment (map-hifi,
    either strand) holds the whole read - fewer than `edge` (LARGE) unaligned bases at each read end, except where the
    alignment reaches within `edge` of the molecule's own end (the molecule's host flanks are finite, the read runs on
    past them) - at >= `min_identity` (mlen / blen) with no inserted or deleted run of LARGE bases or more (a structural
    difference, the crossing rule's LARGE). A read that leaves the molecule (host the molecule does not hold, another
    event) is two pieces or a clipped piece and does not fit. `materials`: when given, only the reads holding one of
    them (>= MATERIAL_MIN matching bases, or as many as a shorter material has; no identity bar here, so a read with
    the material and an event inside it is tested and fails) are tested: a read without the row's material is no read
    of the row's molecule nor of another (a host read of the flank fits every molecule there). Returns ({name: (r_st, r_en, cigar, strand)} of the fitting reads, the set of tested names).

    The one test of "has this row a read of its own": a two-junction row whose tested reads all fit an insertion's
    molecule is a view of a junction inside that molecule (an insert holding a copy of a host block S followed by K
    more bases: reads from the insert's end align S onto the host copy and K before the target junction, a
    "replacement" from S's host end to the insertion site), not a second allele; a real replacement has reads crossing
    its own far junction from the host beyond the block, which the molecule does not hold (`cli.cmd_extend` M157's
    exemption, `translocation._fold_junction_views`)."""
    fit, tested = {}, set()
    if not molecule or not reads:
        return fit, tested
    mol = molecule.upper()
    L = len(mol)
    conf = confseq.active()
    idx = mappy.Aligner(seq=mol, preset=platform.active().map_preset, n_threads=1)
    mats = [(mappy.Aligner(seq=m.upper(), preset=platform.active().map_preset, n_threads=1), min(MATERIAL_MIN, len(m)))
            for m in materials if m and len(m) >= LARGE]
    for n, q in reads.items():
        if not q:
            continue
        q = q.upper()
        if mats and not any(h.mlen >= need for mi, need in mats for h in mi.map(q)):
            continue
        tested.add(n)
        for h in idx.map(q):
            if not h.is_primary:
                continue
            before = h.q_st if h.strand == 1 else len(q) - h.q_en      # read bases left of r_st on the molecule
            after = len(q) - h.q_en if h.strand == 1 else h.q_st       # read bases right of r_en
            # ont: a whole read against the molecule at its raw identity fails by the read's own error (five reads of one
            # 44.9 kb replacement at 0.946 to 0.962, 0.997 or more over the columns where read and molecule are confident;
            # kpn AF8_1_C:2433177), and one failing read leaves the row a record of its own: the bar reads the identity
            # over the both-confident columns at the unchanged cut (`confseq.stat_hit`, the bases of a big indel counted
            # as mlen / blen counts them)
            if ((before < edge or h.r_st < edge) and (after < edge or h.r_en > L - edge)
                    and not any(op in (1, 2) and ln >= LARGE for ln, op in h.cigar)
                    and (confseq.stat_hit(h, q, mol, keep_big=True).passes(min_identity) if conf
                         else h.mlen / max(h.blen, 1) >= min_identity)):
                fit[n] = (h.r_st, h.r_en, h.cigar_str, h.strand)
                break
    return fit, tested


def event_reads(path: Path, events: list, reads: list, windows: dict) -> list:
    """Which reads of a molecule support which of its events: per event of the described haplotype `path`,
    (reads crossing either junction, reads crossing the left junction, reads crossing the right junction), each in
    `reads` order. A read supports an event only where it crosses one of that event's junctions (`event_marks`) on
    the haplotype by `crosses` - MARGIN bases each side, as far as the haplotype holds them (it holds what its reads
    hold; a read running off the haplotype's end holds them all), and fewer than LARGE indel bases there. One molecule's haplotype carries every event its longest reads
    span, and a read that ends between two of them, or begins after the first, never reached the other: near_s3
    277193 / 277251, cell-6 reads ending inside an inserted IS counted for the cell-5 deletion 58 bp beyond it;
    cpr_s1 14445, the reads of an insertion 3.3 kb away counted for it (2026-10-06)."""
    placed = place_reads(path.seq, {n: windows[n] for n in reads if n in windows})
    L = len(path.seq)
    out = []
    for ev in events:
        ml, mr = event_marks(ev)
        left = _crossing_at(placed, L, ml, reads)
        right = left if mr == ml else _crossing_at(placed, L, mr, reads)
        either = set(left) | set(right)
        out.append(([n for n in reads if n in either], left, right))
    return out


def _crossing_at(placed: dict, L: int, m: int, reads: list) -> list:
    """The reads of `reads` (in that order) whose placements on a haplotype of length L (`place_reads`) cross its
    position m by `crosses`: MARGIN bases each side as far as the haplotype holds them, a read running off the
    haplotype's end covering what it does not hold."""
    a, b = min(MARGIN, m), min(MARGIN, L - m)

    def fits(h) -> bool:
        s, e, c, off_s, off_e = h
        # where the haplotype holds fewer than MARGIN bases, a read whose bases run off its end covers them all
        aa = m - s if off_s and a < MARGIN and s <= m else a
        bb = e - m if off_e and b < MARGIN and e >= m else b
        return crosses(s, e, c, m, margin=aa, margin_r=bb)
    return [n for n in reads if any(fits(h) for h in placed.get(n, ()))]


def junction_reads(path: Path, reads: list, windows: dict) -> list:
    """The reads of a ONE-SIDED haplotype that cross its host junction (`path.jr_q` for one_sided_R, `path.jl_q` for
    one_sided_L) on the haplotype, by the test `event_reads` applies to each junction of a two-sided path: one rule
    for both, a read supports a junction only where it crosses it. fp d100_none 1000382 (2026-10-08): a consensus no
    read carries described a one-sided junction that neither of its two reads crosses, and the row took both."""
    if path.anchoring == "one_sided_R":
        m = path.jr_q if path.jr_q is not None else path.pieces[0].q_en
    elif path.anchoring == "one_sided_L":
        m = path.jl_q if path.jl_q is not None else path.pieces[-1].q_st
    else:
        raise ValueError(f"junction_reads: a one-sided path, not {path.anchoring}")
    placed = place_reads(path.seq, {n: windows[n] for n in reads if n in windows})
    return _crossing_at(placed, len(path.seq), m, reads)


# ------------------------------------------------------------------------------------------------- rows
def _seq_id(seq: str) -> str:
    import hashlib
    return hashlib.sha1(seq.upper().encode()).hexdigest()[:16]


def rows_from_path(path: Path, events: list, reads: list, support_left: int, support_right: int, ident: tuple = (None, None, None),
                   edge: int = 0, by: str = "junction_consensus", fa=None, walk_id: str = "", max_read_names: int = 50,
                   per_event: Optional[list] = None) -> list:
    """Row-table rows for one described haplotype, in the candidate table's columns plus the additive ones
    (`path`, `anchoring`, `far_anchor`, `source`, `source_strand`, `host_derived`, `hap_group`, `closed_by`). `support_left` /
    `support_right` = the reads at the left (R-clipped) / right (L-clipped) junction, the table's `support_l` /
    `support_r` (candidates.py's convention: a CLIP_R_ONLY row counts its reads in support_l). INS / REP rows export
    their ALT to `fa` (`alt_seq` = its sha1 pointer, M07); a one-sided path is a CLIP_R_ONLY / CLIP_L_ONLY row at its
    host junction with the tail as a PARTIAL record; a foreign path is one FOREIGN row (never printed; exported so
    the graph can use the walk) over the host-placed span it holds; several events of one path share `hap_group`.
    `per_event` (one entry per event: {reads, support_l, support_r, ident}) gives each event row its OWN reads - the
    molecule's reads that cross that event's junctions (`event_reads`); without it every event takes `reads` (a
    closed extension walk, whose reads are names only)."""
    contig = path.contig
    base = dict(contig=contig, edge=edge, id_median=ident[0], id_min=ident[1], id_max=ident[2],
                reads=",".join(reads[:max_read_names]), support=len(reads), support_l=support_left, support_r=support_right,
                partners="", inner="", site_id="", allele="", hub=0, hub_partners="", paired_by="", junction_r=None,
                junction_l=None, shared_free="", path=path.to_string(), anchoring=path.anchoring, far_anchor="",
                source="", source_strand="", host_derived=0, hap_group="", alt_seq="", status="", closed_by="")
    rows = []
    if path.anchoring == "foreign":
        hp = [p for p in path.pieces if p.kind == "ref" and p.contig == contig]
        if not hp:
            return []
        r = dict(base)
        r.update(type="FOREIGN", start=min(p.r_st for p in hp), end=max(p.r_en for p in hp), size=0, ins_size=0,
                 alt_seq=_seq_id(path.seq), status=f"foreign molecule: anchored in host at neither end ({path.to_string()})")
        if fa is not None:
            fa.write(f">{contig}:{r['start']}-{r['end']} FOREIGN ins_size=0 del_size=0 reads={len(reads)} by=foreign_walk\n{path.seq}\n")
        return [r]
    if path.anchoring in ("one_sided_R", "one_sided_L"):
        r = dict(base)
        if path.anchoring == "one_sided_R":
            j = path.jr; tail = path.seq[path.jr_q if path.jr_q is not None else path.pieces[0].q_en:]
            r.update(type="CLIP_R_ONLY", start=j, end=j, junction_r=j, support_l=len(reads), support_r=0)
            side = "R"
        else:
            j = path.jl; tail = path.seq[:path.jl_q if path.jl_q is not None else path.pieces[-1].q_st]
            r.update(type="CLIP_L_ONLY", start=j, end=j, junction_l=j, support_l=0, support_r=len(reads))
            side = "L"
        r.update(size=len(tail), ins_size=len(tail),
                 far_anchor="" if path.far_anchor is None else f"{path.far_anchor[0]}:{path.far_anchor[1]}-{path.far_anchor[2]}:{path.far_anchor[3]}",
                 status=f"one-sided: {len(tail)} bp known tail ({path.to_string()})"
                        + (f"; the tail reaches a placed block at {path.far_anchor[0]}:{path.far_anchor[1]}-{path.far_anchor[2]}:{path.far_anchor[3]}"
                           if path.far_anchor else ""))
        if fa is not None and tail:
            rid = reads[0] if reads else ""
            fa.write(f">{contig}:{j}-{j} {r['type']} PARTIAL side={side} allele=1/1 reads={len(reads)} len={len(tail)} read={rid} by=consensus{confseq.conf_word(tail)}\n{tail}\n")
        return [r]
    for k, ev in enumerate(events):
        r = dict(base)
        if per_event is not None:
            own = per_event[k]
            r.update(reads=",".join(own["reads"][:max_read_names]), support=len(own["reads"]), support_l=own["support_l"],
                     support_r=own["support_r"], id_median=own["ident"][0], id_min=own["ident"][1], id_max=own["ident"][2])
        # the closure: a TWO-SIDED path's events were joined by what wrote it (`by`: the reads' own anchored windows,
        # a crossing read, two sides' tails bridged, the extension's meeting walks); the graph's R1 reads this column
        # (graph.closure_evidence), the status text below is for the reader
        r.update(type=ev.type, start=ev.start, end=ev.end, size=ev.size, ins_size=ev.ins_size,
                 closed_by=by if path.anchoring == "two_sided" else "",
                 junction_r=ev.jr, junction_l=ev.jl, hap_group=walk_id if len(events) > 1 else "",
                 source=ev.source, source_strand=ev.source_strand, host_derived=int(ev.host_derived))
        note = f"{by}: {ev.type} from the described haplotype ({path.to_string()})"
        if ev.host_derived:
            note += f"; host-derived insertion of {ev.source}" + (f", {ev.extras[0]} + {ev.extras[1]} bp of other material beside the block" if any(ev.extras) else "")
        if ev.repeat_copies:
            note += f"; {len(ev.repeat_copies)} repeat copy(ies) of {sum(ev.repeat_copies)} bp inside the material"
        if ev.merged > 1:
            note += f"; net of {ev.merged} array departures (M67)"
        if ev.homlen:
            note += f"; junction homology {ev.homlen} bp"
        r["status"] = note
        if ev.type in ("INS", "REP") and ev.alt:
            r["alt_seq"] = _seq_id(ev.alt)
            if fa is not None:
                fa.write(f">{contig}:{ev.start}-{ev.end} {ev.type} ins_size={ev.ins_size} del_size={0 if ev.type == 'INS' else ev.end - ev.start + 1} reads={r['support']} by={by}\n{ev.alt}\n")
        rows.append(r)
    return rows
