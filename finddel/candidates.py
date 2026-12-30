"""Candidate rows of a signals table: junction clustering, then candidate walks from reads (finddel/molecules.py).

All positions 1-based (closed intervals; INS = base before the insertion). The clusterers of this module turn the
signals of one contig into junctions (deletion / replacement placements merged by aligning reads, insertions by
rotation, clips by junction, duplication / inversion split reads by position); they are not typed here. The rows
come from `molecules.molecules_from_junctions`: each breakend's reads clustered into alleles by their far-side
sequence, each allele's consensus haplotype described against the reference once (haplotype.describe) and its
events written by one convention (haplotype.events_from_path). Row types: DEL / INS / REP / INV / DUP (two-sided
walks), CLIP_R_ONLY / CLIP_L_ONLY (one-sided walks, the consensus tail exported as the PARTIAL seed of the
extension), INS_PAIR / REP_PAIR (two one-sided walks nominated by distance: the extension must join them),
FOREIGN (a molecule anchored in host at neither end: never a record), XCTG_LINK (cross-contig evidence).
Rows within edge_dist of a contig end are flagged edge=1 (assembly boundary, not an event); deletions longer than
wrap_frac x contig length edge=2 (reads wrapping around a circular contig). Support counts unique reads.
"""
from __future__ import annotations

import sys
import collections
from dataclasses import dataclass
from statistics import median
from typing import Optional

import pandas as pd
import pysam

from . import confseq
from .normalize import RefSeq, canonical_deletion, repeat_block


def _present_cols(path, cols):
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
    return [c for c in cols if c in header]

from .signals import (CIGAR_DEL, CIGAR_INS, SPLIT_DEL, SPLIT_INS, SPLIT_REP, CIGAR_REP, CLIP_L, CLIP_R, SPLIT_INV_A, SPLIT_INV_B,
                      SPLIT_XCTG, SPLIT_DUP, JUNCTION_FLANK)

BIG_KINDS = [CIGAR_DEL, CIGAR_INS, SPLIT_DEL, SPLIT_INS, SPLIT_REP, CIGAR_REP, SPLIT_DUP]
# One deletion (or replacement) reaches the table by two routes: minimap2 writes a read either as one alignment with
# a D operation (CIGAR_DEL) or as primary + supplementary (SPLIT_DEL); which one depends on the read, not on the event
# (susan 543_C 1802416: 5 CIGAR reads and 18 split reads of the same 9,616 bp deletion, identical junction sequence).
# The two kinds are therefore clustered together; 51 of the 726 DEL rows of the 35-genome susan batch were such
# CIGAR / split twins of one deletion (shuai, 2026-09-18).
CLUSTER_FAMILY = {CIGAR_DEL: SPLIT_DEL, CIGAR_REP: SPLIT_REP, CIGAR_INS: SPLIT_INS}
# CIGAR_INS and SPLIT_INS are one family too (2026-09-24): a split read's junction sits one base over the CIGAR
# carriers' inside a micro-homology; `_cluster_ins` joins the two readings of one insertion by the rotation test.
# Placements of the DEL / REP families (identical (pos, end)) are merged by ALIGNING READS, never by a distance
# tolerance (shuai, 2026-09-18): the junction segment of one placement's representative read, trimmed by
# JUNCTION_TRIM at both ends, must align inside the other placement's representative segment at JUNCTION_IDENTITY,
# both ways (edlib HW: the trim absorbs the placement shift inside a junction homology, up to JUNCTION_TRIM bp).
# Read against read, not read against a reference haplotype: at susan 4_C 391048 all 22 reads of one placement carry
# another variant within 500 bp of the junction and differ from the reference-built haplotype by 223 edits while
# agreeing with each other. Evidence: 4_C 517845-520712 (11 reads) and 518764-521584 (18 reads) are two deletions
# 900 bp apart (segments differ by ~500 edits per kb) that the 1 kb tolerance had merged into one 29-read row; the
# same deletion at CIGAR-left-aligned and split-right-aligned placements (543_C, 46 bp apart) fits at 0-2 edits.
JUNCTION_IDENTITY = 0.99            # the extension recruit identity
JUNCTION_TRIM = 150                 # bases dropped from each end of the query segment: the largest placement shift absorbed
COLS = ["contig", "pos", "end", "kind", "size", "ins_size", "read_id", "strand", "mapq", "identity", "partner"]


@dataclass
class Cluster:
    contig: str
    kind: str
    start: int
    stop: int          # last signal pos in the cluster (0-based)
    n: int
    med_size: float
    max_size: int
    med_end: Optional[float]
    med_ins: Optional[float]
    reads: list
    id_median: Optional[float] = None   # supporting-read alignment identity (event gap excluded)
    id_min: Optional[float] = None
    id_max: Optional[float] = None
    mode_start: Optional[int] = None    # most common pos among the counted signals
    mode_end: Optional[int] = None      # most common end among the counted signals
    seg_start: Optional[int] = None     # SPLIT_DUP only: earliest start of the junction reads' end-side segments
    members: Optional[list] = None      # clip clusters: [(read_id, kind, pos)] of the counted primary signals
    far: Optional[tuple] = None         # split clusters: (far_a min, far_a max, far_b min, far_b max) of the counted reads'
    #   segments (signals.Signal.far_a / far_b); bounded_block_rows asks whether any read reaches beyond a block boundary


def _cluster_1d(sub: pd.DataFrame, tol: int) -> list[Cluster]:
    """sub: rows of one contig and one kind, sorted by pos: single linkage within `tol`."""
    out = []
    cur = []
    last = None
    for row in sub.itertuples(index=False):
        if last is not None and row.pos - last > tol:
            out.append(_finish(cur))
            cur = []
        cur.append(row)
        last = row.pos
    if cur:
        out.append(_finish(cur))
    return out


MAX_READ_NAMES = 50   # read names kept per row (allele assignment, refine); VCF shows the first five


def _split_by_size(rows: list, min_diff: int = 50, frac: float = 0.10) -> list[list]:
    """Split one positional cluster of exact-size insertion signals into size groups: sorted sizes are cut where
    consecutive values differ by more than max(min_diff, frac x size). Two inserted elements of different length
    at one site (multi-allelic insertion) then give separate exact rows instead of one median size."""
    rows = sorted(rows, key=lambda r: r.size)
    groups, cur = [], [rows[0]]
    for r in rows[1:]:
        if r.size - cur[-1].size > max(min_diff, frac * cur[-1].size):
            groups.append(cur); cur = []
        cur.append(r)
    groups.append(cur)
    return groups


def _split_by_end(rows: list, tol: int) -> list[list]:
    """Split one positional cluster of deletion-like signals by their END: signals whose ends differ by more than
    `tol` are different events (two deletions sharing a start, or ambiguous split placements of reads jumping to
    different places) and must not share one row, whose size would otherwise be a median over unrelated events
    while its coordinates are the modes (susan 2678_C: DEL 292493-537468 reported with SVLEN 285,005)."""
    rows = sorted(rows, key=lambda r: (r.end if pd.notna(r.end) else r.pos))
    groups, cur = [], [rows[0]]
    for r in rows[1:]:
        e_prev = cur[-1].end if pd.notna(cur[-1].end) else cur[-1].pos
        e = r.end if pd.notna(r.end) else r.pos
        if e - e_prev > tol:
            groups.append(cur); cur = []
        cur.append(r)
    groups.append(cur)
    return groups


def _cluster_del(sub: pd.DataFrame, tol: int) -> list[Cluster]:
    """Positional clustering, then a split by end, for deletion-like signals (CIGAR/SPLIT DEL and REP)."""
    out = []
    cur = []
    last = None
    for row in sub.itertuples(index=False):
        if last is not None and row.pos - last > tol:
            out.extend(_finish(g) for g in _split_by_end(cur, tol))
            cur = []
        cur.append(row)
        last = row.pos
    if cur:
        out.extend(_finish(g) for g in _split_by_end(cur, tol))
    return out


def _read_identity(rows) -> Optional[float]:
    vals = [float(r.identity) for r in rows if getattr(r, "identity", None) is not None and pd.notna(r.identity)]
    return min(vals) if vals else None


def _same_insertion(p1: int, s1: str, p2: int, s2: str, ref: str, read_identity: Optional[float], min_identity: float = 0.98) -> bool:
    """Two exact insertions written at p1 < p2 (1-based base before the insert) are ONE insertion when the
    sequence s1 inserted after p1 and s2 inserted after p2 give the same molecule: ref[p1+1..p2] + s2 ==
    s1 + ref[p1+1..p2] within the reads' error budget (finddel/normalize.insert_at: an insertion has no position of
    its own inside a micro-homology, the aligner writes it at any offset of the homology). No window: the
    equality itself is the test, and two different insertions of one size 196 bp apart (2678_C 1094642 / 1094838)
    fail it whatever their distance."""
    from .bridge import _same_sequence
    mid = ref[p1:p2]
    return _same_sequence(mid + s2, s1 + mid, min_identity, read_identity)


def _cluster_ins(sub: pd.DataFrame, tol: int, seqs: Optional[dict] = None, ref: Optional[str] = None) -> list[Cluster]:
    """Exact-size insertion signals (CIGAR_INS / SPLIT_INS): a positional pre-cluster (tol), a size split, and
    within one size group the reads at ONE position are one insertion while reads at different positions join
    only when the rotation test proves them the same molecule (`_same_insertion`; `seqs` = {(read, kind, pos):
    inserted sequence}, `ref` = the contig). Without sequences or a reference the size group stays one cluster
    (the old positional rule)."""
    out = []
    cur = []
    last = None

    def finish_group(g):
        if not seqs or ref is None:
            return [_finish(g)]
        by_pos: dict[int, list] = {}
        for r in g:
            by_pos.setdefault(int(r.pos), []).append(r)
        pos_list = sorted(by_pos)
        parent = {p: p for p in pos_list}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for a_i, p1 in enumerate(pos_list):
            for p2 in pos_list[a_i + 1:]:
                if find(p1) == find(p2):
                    continue
                s1 = max((seqs.get((r.read_id, r.kind, p1)) or "" for r in by_pos[p1]), key=len)
                s2 = max((seqs.get((r.read_id, r.kind, p2)) or "" for r in by_pos[p2]), key=len)
                if s1 and s2 and p2 - p1 < max(len(s1), len(s2)) and \
                        _same_insertion(p1, s1, p2, s2, ref, _read_identity(by_pos[p1] + by_pos[p2])):
                    parent[find(p2)] = find(p1)
        groups: dict[int, list] = {}
        for p in pos_list:
            groups.setdefault(find(p), []).extend(by_pos[p])
        return [_finish(rows) for rows in groups.values()]

    for row in sub.itertuples(index=False):
        if last is not None and row.pos - last > tol:
            for g in _split_by_size(cur):
                out.extend(finish_group(g))
            cur = []
        cur.append(row)
        last = row.pos
    if cur:
        for g in _split_by_size(cur):
            out.extend(finish_group(g))
    return out


def _same_junction(side: str, p1: int, t1: str, p2: int, t2: str, ref: Optional[str], read_identity: Optional[float],
                   min_identity: float = 0.98, min_shared: int = 50) -> bool:
    """Two clips of one side at p1 < p2 are ONE junction when the tails prove the shift. CLIP_R (the tail follows
    the last aligned base): the read clipped at p1 stopped p2 - p1 bases early, so its tail must begin with the
    reference p1+1..p2 and then agree with the other tail; CLIP_L (the tail precedes the first aligned base): the
    read clipped at p2 stopped early, its tail must end with the reference p1..p2-1 and agree with the other tail
    before that. Agreement is the reads' own error budget over the shared length (bridge._same_sequence); the shift
    is allowed exactly as far as the tails prove it, never by a window (2678_C 27406: 12 L clips at 28276 and one
    at 28067 whose tail is another sequence; 1020245: four junctions within 590 bp chained into one row).

    The shift bases and the shared bases are judged as ONE stretch under one error budget. The first version
    tested the d shift bases on their own, at a budget of 0.02 d, i.e. zero edits for any shift under 50 bp; but a
    read is clipped a few bases beside the junction precisely because its own error sits there (the aligner stops
    where the bases stop matching), so the test refused exactly the reads it exists for: the stress seeds 4-6, s4
    121906 x3 / 121909 (tail ends GAA against reference AAG, a 1 bp indel error) and seeds 1-3 s3 965566 x6 /
    965568 (GT against TG), where the shared parts agree at 2-8 edits over 333-1268 bp."""
    from .bridge import _same_sequence
    d = p2 - p1
    if side == "R":
        early, other = t1, t2                    # early = the tail of the read that stopped before the junction
        if len(early) - d < min_shared:
            return False
        n = min(len(early) - d, len(other))
        if ref is None or d == 0:
            return _same_sequence(early[d:d + n], other[:n], min_identity, read_identity)
        return _same_sequence(early[:d + n], ref[p1:p2] + other[:n], min_identity, read_identity)
    early, other = t2, t1
    if len(early) - d < min_shared:
        return False
    n = min(len(early) - d, len(other))
    if ref is None or d == 0:
        return _same_sequence(early[len(early) - d - n:len(early) - d], other[len(other) - n:], min_identity, read_identity)
    return _same_sequence(early[len(early) - d - n:], other[len(other) - n:] + ref[p1 - 1:p2 - 1], min_identity, read_identity)


def _cluster_clips(sub: pd.DataFrame, side: str, seqs: Optional[dict], ref: Optional[str],
                   per_pos: int = 3) -> list[Cluster]:
    """Clip clusters by JUNCTION (2026-09-24, round 18; before: `_cluster_1d` within clip_tol 500 bp by single
    linkage, the row placed at the FIRST clip of the chain, M25). Clips at one position are one junction; clips at
    different positions join only when `_same_junction` proves the shift from their tails (up to `per_pos` longest
    tails of each position are tried). The cluster's position is the junction its reads share: the most common
    position, ties to the furthest-extended alignment (the larger position for CLIP_R, the smaller for CLIP_L);
    start == stop. Reads of one junction with different tails stay together as tail alleles (per-allele bridging,
    round 15)."""
    rows = list(sub.itertuples(index=False))
    if not rows:
        return []
    by_pos: dict[int, list] = {}
    for r in rows:
        by_pos.setdefault(int(r.pos), []).append(r)
    pos_list = sorted(by_pos)
    parent = {p: p for p in pos_list}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    def tails(p):
        ts = [(seqs or {}).get((r.read_id, r.kind, p)) for r in by_pos[p]]
        ts = sorted((t for t in ts if isinstance(t, str) and t), key=len, reverse=True)
        return ts[:per_pos]
    if seqs:
        for a_i, p1 in enumerate(pos_list):
            t1s = tails(p1)
            if not t1s:
                continue
            reach = max(map(len, t1s))
            for p2 in pos_list[a_i + 1:]:
                if p2 - p1 >= reach and side == "R":
                    break
                if find(p1) == find(p2):
                    continue
                t2s = tails(p2)
                rid = _read_identity(by_pos[p1] + by_pos[p2])
                if any(_same_junction(side, p1, t1, p2, t2, ref, rid) for t1 in t1s for t2 in t2s):
                    parent[find(p2)] = find(p1)
    groups: dict[int, list] = {}
    for p in pos_list:
        groups.setdefault(find(p), []).append(p)
    out = []
    for ps in groups.values():
        members = [r for p in ps for r in by_pos[p]]
        c = _finish(members)
        counts = {p: len(by_pos[p]) for p in ps}
        best = max(counts.values())
        tie = [p for p, n in counts.items() if n == best]
        junction = max(tie) if side == "R" else min(tie)
        c.start = c.stop = c.mode_start = junction
        c.members = [(r.read_id, r.kind, int(r.pos)) for r in members]
        out.append(c)
    return sorted(out, key=lambda c: c.start)


def load_seqs(signals_tsv: str, kinds=(CLIP_L, CLIP_R, CIGAR_INS, SPLIT_INS, CIGAR_REP, SPLIT_REP)) -> dict:
    """{contig: {(read_id, kind, pos): clip_seq}} of the rows of the given kinds: the clipped tails and the
    inserted sequences the clustering by junction and by rotation needs (`_cluster_clips`, `_cluster_ins`)."""
    out: dict = {}
    cols = _present_cols(signals_tsv, ["contig", "pos", "kind", "read_id", "clip_seq"])
    if "clip_seq" not in cols:
        return out
    for chunk in pd.read_csv(signals_tsv, sep="\t", usecols=cols, dtype={"contig": str, "kind": str, "read_id": str, "clip_seq": str}, chunksize=200000):
        seqs_from_frame(chunk, kinds, out)
    return out


def seqs_from_frame(df: pd.DataFrame, kinds=(CLIP_L, CLIP_R, CIGAR_INS, SPLIT_INS, CIGAR_REP, SPLIT_REP),
                    out: Optional[dict] = None) -> dict:
    """`load_seqs` on a signals frame already in memory (one that carries clip_seq)."""
    out = {} if out is None else out
    if "clip_seq" not in df.columns:
        return out
    chunk = df[df.kind.isin(list(kinds))]
    for row in chunk[["contig", "read_id", "kind", "pos", "clip_seq"]].itertuples(index=False):
        if isinstance(row.clip_seq, str) and row.clip_seq:
            out.setdefault(str(row.contig), {})[(row.read_id, row.kind, int(row.pos))] = row.clip_seq
    return out


def row_junctions(t: str, start: int, end: int) -> tuple:
    """(R clip position, L clip position) of a clip-derived row: INS_PAIR R at start, L at start + 1; REP_PAIR R at
    start - 1, L at end + 1; CLIP_R_ONLY R at start; CLIP_L_ONLY L at start. None for a side the row has not."""
    if t == "INS_PAIR":
        return start, start + 1
    if t == "REP_PAIR":
        return start - 1, end + 1
    if t == "CLIP_R_ONLY":
        return start, None
    if t == "CLIP_L_ONLY":
        return None, start
    return None, None


def _junctions_of(t: str, start: int, end: int, jr=None, jl=None) -> tuple:
    """The row's two junctions: a pair row's clusters' OWN junctions, recorded when the pair was made (`junction_r`
    = the R cluster's last aligned base, `junction_l` = the L cluster's first aligned base), else the geometry of
    the type (`row_junctions`). An L cluster lying up to REP_MIN bp before the R junction's next base (junction
    homology, a target-site duplication: (h)) keeps its own position; the INS_PAIR convention start / start + 1
    is the row's VCF position, not where its L reads are clipped. Round 18 (q), grid v4 s6 INS 476629: 54 R clips
    at 476630 and 53 L clips at 476630 (a 1-base homology), the 108-read INS_PAIR's L junction written 476631, no
    L tail collected at the exact junction, the row dropped as "tails are reference flank"."""
    r0, l0 = row_junctions(t, start, end)
    if t in ("INS_PAIR", "REP_PAIR"):
        ok = lambda v: v is not None and not (isinstance(v, float) and pd.isna(v)) and str(v) not in ("", "nan")
        return (int(jr) if ok(jr) else r0, int(jl) if ok(jl) else l0)
    return r0, l0


def _row_reads(reads) -> tuple:
    """(set of read names, complete?) of a row's `reads` column (capped at MAX_READ_NAMES names)."""
    names = [x for x in str(reads).split(",") if x] if isinstance(reads, str) else []
    return set(names), len(names) < MAX_READ_NAMES


@dataclass
class Placement:
    """Primary signals of one contig and family with identical CANONICAL (pos, end): one deleted interval, however
    the aligner wrote it. `array` is the tandem array the deleted block belongs to, when it belongs to one."""
    contig: str
    family: str
    start: int
    end: Optional[int]
    rows: list
    array: Optional[tuple] = None


def _placements(sub: pd.DataFrame, contig: str, family: str, ref: Optional[RefSeq] = None) -> list[Placement]:
    """One placement = one interval the aligner deleted, in its CANONICAL form (finddel/normalize.py): the offset
    inside a micro-homology or a tandem array is the aligner's choice, not evidence, and two reads of one deletion
    are one placement however far apart their gaps were written. The rows keep the coordinates they came with."""
    groups: dict = {}
    for row in sub.itertuples(index=False):
        # a replacement's insert is part of the event: reads with another insert length at the same breakpoints are
        # another placement (the sequence test then decides; inserts of the same length but different sequence are
        # alleles for bridge_candidates)
        ins = int(row.ins_size) if family == SPLIT_REP and pd.notna(getattr(row, "ins_size", None)) else 0
        pos, end = int(row.pos), None if pd.isna(row.end) else int(row.end)
        array = None
        if ref is not None and end is not None and end >= pos:
            can = canonical_deletion(ref, contig, pos, end)
            pos, end, array = can.start, can.end, can.array
        key = (pos, end, ins)
        groups.setdefault(key, ([], array))[0].append(row)
    return [Placement(contig, family, k[0], k[1], rows, array)
            for k, (rows, array) in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0, kv[0][2]))]


def _overlapping_pairs(pl: list[Placement]) -> list[tuple[int, int]]:
    """Index pairs whose deleted intervals share a base: two CANONICAL placements of one deletion overlap (they are
    the same interval up to the size the reads disagree on), so this is the only pre-filter. Closest pairs first, so
    a chain of jittered placements is united before distant pairs are even tested. On raw coordinates the premise
    fails wherever the homology is longer than the deletion, which is exactly a tandem array: grid v3 seed 1 had
    the 17 reads of one 300 bp deletion written over 3.3 kb of a 60 bp x 60 array, in five chains that never met."""
    out = []
    for i in range(len(pl)):
        if pl[i].end is None:
            continue
        for j in range(i + 1, len(pl)):
            if pl[j].end is None:
                continue
            if pl[j].start > pl[i].end:
                break           # sorted by start: nothing further overlaps i
            out.append((abs(pl[i].start - pl[j].start) + abs(pl[i].end - pl[j].end), i, j))
    return [(i, j) for _, i, j in sorted(out)]


def _representative(pl: Placement) -> Optional[tuple[str, str, int]]:
    """(read_id, junction_seq, insert length) of the read with the longest junction segment (ties: highest identity,
    then read name); None when no read of the placement carries one (hard-clipped primary)."""
    best = None
    for r in pl.rows:
        js = getattr(r, "junction_seq", None)
        if not isinstance(js, str) or not js:
            continue
        idt = getattr(r, "identity", None)
        ins = getattr(r, "ins_size", None)
        key = (len(js), 0.0 if idt is None or pd.isna(idt) else float(idt), r.read_id)
        if best is None or key > best[0]:
            best = (key, (r.read_id, js, 0 if ins is None or pd.isna(ins) else int(ins)))
    return best[1] if best else None


def _reads_fit(query_seg: str, target_seg: str, min_identity: float = JUNCTION_IDENTITY, trim: int = JUNCTION_TRIM) -> bool:
    """Does the junction segment of one read (trimmed at both ends) align inside the other read's segment at
    min_identity? Two placements of one event are the same molecule read at a shifted window; two events differ
    around the junction by at least their shift / size difference / insert."""
    import edlib
    t = min(trim, len(query_seg) // 4)
    q = query_seg[t:len(query_seg) - t].upper()
    if not q or not target_seg:
        return False
    res = edlib.align(q, target_seg.upper(), mode="HW", task="distance")
    return 0 <= res["editDistance"] <= (1 - min_identity) * len(q)


def _spans_junction(seg: str, ins_size: int, trim: int = JUNCTION_TRIM) -> bool:
    """Does the junction stay inside the segment after the trim, whatever the split of its flanks?

    signals.py writes up to JUNCTION_FLANK read bases on each side of the junction, the insert (and, for a CIGAR
    replacement, up to 50 bases of match between the D and the I operation) in between, and cuts the window at the
    read's own aligned bases. The two flanks therefore sum to len(seg) - insert - 50 while neither is longer than
    JUNCTION_FLANK, so the SHORTER one is at least that sum minus JUNCTION_FLANK. Which side was cut is not
    recorded, so the segment may be trimmed only while that bound exceeds the trim."""
    flanks = len(seg) - max(int(ins_size or 0), 0) - (50 if ins_size else 0)
    return flanks - JUNCTION_FLANK > trim


def _placements_fit(a: tuple[str, int], b: tuple[str, int], min_identity: float = JUNCTION_IDENTITY,
                    trim: int = JUNCTION_TRIM) -> bool:
    """Do two representative junction segments (segment, insert length) show the same molecule?

    Both directions first: two segments of the same extent contain each other, and that is the strongest evidence.
    It is not, however, evidence that can exist when the two windows have different LENGTHS. A read whose alignment
    ends near the junction has a short flank there, so its window is shorter than one of a read with both flanks
    complete, and a query longer than its target cannot be contained in it: edlib HW then counts the window's own
    overhang as edits. grid v4 main_af0.3_d50_s8 measures it - the same pair of reads scores 14 edits with the short
    window as query and 116 the other way, and the placements of one replacement split into a full-window group and
    a truncated-window group at three loci (three of the six wrong records of that grid). The shorter window is
    therefore asked alone, and only while it still spans its own junction after the trim."""
    if _reads_fit(a[0], b[0], min_identity, trim) and _reads_fit(b[0], a[0], min_identity, trim):
        return True
    # containment alone is weaker evidence, so it may only answer a difference in the FLANKS. Two reads of one
    # molecule carry the same inserted bases up to their own error, while a shorter insert can sit INSIDE a longer
    # one: susan 1230_C 484166 has five reads claiming a 123 kb replacement with inserts of 1,484 to 7,833 bases,
    # and the one-way test made them one row of 32 reads. The bar is the one the comparison already uses.
    if abs(a[1] - b[1]) > (1 - min_identity) * max(len(a[0]), len(b[0])):
        return False
    q, t = (a, b) if len(a[0]) <= len(b[0]) else (b, a)
    return _spans_junction(q[0], q[1], trim) and _reads_fit(q[0], t[0], min_identity, trim)


def _same_array_block(a: Placement, b: Placement) -> bool:
    """Two blocks of one tandem array whose lengths differ by less than one unit: one event.

    An array decides at the resolution of its unit. A difference of a whole unit is a different number of units,
    i.e. a different allele; less than a unit is the reads' own noise, which in a periodic region moves the gap (an
    indel error anywhere in the array is traded against it). Grid v3 seed 1: one 300 bp deletion in a 60 bp x 60
    array, written as 299 bp by 11 reads, 301 by 4 and 302 by 2, at 17 different offsets."""
    if a.array is None or a.array != b.array or a.end is None or b.end is None:
        return False
    unit = a.array[2]
    return a.start == b.start and abs((a.end - a.start) - (b.end - b.start)) < unit


def merge_placements(pl: list[Placement], min_identity: float = JUNCTION_IDENTITY) -> tuple[list[list[Placement]], dict]:
    """Union placements whose representative reads fit each other's junction segment (both directions).
    Returns (groups ordered by start, stats)."""
    parent = list(range(len(pl)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    stats = dict(placements=len(pl), pairs=0, merged=0, untestable=0, array=0, phase=0)
    reps: dict = {}
    for i, j in _overlapping_pairs(pl):
        ri, rj = find(i), find(j)
        if ri == rj:
            continue
        same_array = pl[i].array is not None and pl[i].array == pl[j].array
        if same_array:
            # the array decides, the reads cannot: every junction window inside it is array sequence, so the
            # junction test answers by where the aligner happened to put the gap (and a window that reaches the
            # array's edge carries flank the others do not have, which makes it answer no).
            if _same_array_block(pl[i], pl[j]):
                parent[rj] = ri
                stats["array"] += 1
            continue
        stats["pairs"] += 1
        for k in (i, j):
            if k not in reps:
                reps[k] = _representative(pl[k])
        if reps[i] is None or reps[j] is None:
            stats["untestable"] += 1
            continue
        if _placements_fit(reps[i][1:], reps[j][1:], min_identity):
            parent[rj] = ri
            stats["merged"] += 1
    groups: dict = {}
    for k in range(len(pl)):
        groups.setdefault(find(k), []).append(pl[k])
    return sorted(groups.values(), key=lambda g: (g[0].start, g[0].end or 0)), stats


def _phase_extended(rows, mode: tuple[int, int], ref: RefSeq, contig: str) -> Optional[tuple[int, int]]:
    """The longest junction of the group that differs from the modal one by whole copies of a tandem array.

    A read whose alignment does not reach past the array can be written at any copy and the aligner gives it the
    shortest gap, so such a read reports a deletion short by whole copies; the reads that report the long one are
    the reads the array could not move (finddel/normalize.py, `repeat_block`). The vote in `_finish` counts them
    all, and at grid v4 seed 3 the four unanchored reads outvoted the three anchored ones and turned a 1,000 bp
    deletion into a 400 bp record. None when no such junction is in the group, i.e. when the mode stands."""
    start, end = mode
    best = None
    for pair in {(int(r.pos), int(r.end)) for r in rows if pd.notna(getattr(r, "end", None))}:
        p_start, p_end = pair
        if p_end == end and p_start < start and repeat_block(ref, contig, p_start, start - 1, before=True):
            cand = (p_start, end)
        elif p_start == start and p_end > end and repeat_block(ref, contig, end + 1, p_end, before=False):
            cand = (start, p_end)
        else:
            continue
        if best is None or cand[1] - cand[0] > best[1] - best[0]:
            best = cand
    return best


def _cluster_del_by_sequence(pl: list[Placement], min_identity: float = JUNCTION_IDENTITY,
                             ref: Optional[RefSeq] = None, contig: str = "") -> tuple[list[Cluster], dict]:
    groups, stats = merge_placements(pl, min_identity)
    out = []
    for g in groups:
        rows = sorted((r for p in g for r in p.rows), key=lambda r: r.pos)
        c = _finish(rows)
        if ref is not None and c.mode_start is not None and c.mode_end is not None:
            pref = _phase_extended(rows, (c.mode_start, c.mode_end), ref, contig)
            if pref is not None and pref != (c.mode_start, c.mode_end):
                c = _finish(rows, prefer=pref)
                stats["phase"] += 1
        out.append(c)
    return out, stats


def _finish(rows, prefer: Optional[tuple[int, int]] = None) -> Cluster:
    """Summarize one group of signals. Every signal comes from a primary (or an accepted supplementary) alignment at
    MAPQ >= 20 (signals.alignment_ok: a secondary is never evidence, 2026-09-18 for the clusters, 2026-11-04 for
    every reader), so one tier is left and the coordinates are the modes over all signals."""
    kind, contig, pos0, pos1 = rows[0].kind, rows[0].contig, int(rows[0].pos), int(rows[-1].pos)
    ends = [r.end for r in rows if pd.notna(r.end)]
    reads = list(dict.fromkeys(r.read_id for r in rows))  # unique reads: SA segments of one read count once
    ids = {r.read_id: r.identity for r in rows if pd.notna(getattr(r, "identity", None))}
    vals = list(ids.values())
    ins_vals = [r.ins_size for r in rows if pd.notna(getattr(r, "ins_size", None))]
    hi = rows
    def _mode(values):
        values = [int(v) for v in values if pd.notna(v)]
        if not values:
            return None
        counts = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        best = max(counts.values())
        return min(v for v, n in counts.items() if n == best)
    # a mixed CIGAR / split cluster is labelled by its majority kind (ties: CIGAR, the single-alignment observation)
    kinds = {}
    for r in rows:
        kinds[r.kind] = kinds.get(r.kind, 0) + 1
    kind = max(sorted(kinds), key=lambda k: (kinds[k], k.startswith("CIGAR")))
    with_end = [r for r in hi if pd.notna(r.end)]
    if kind in (CIGAR_DEL, SPLIT_DEL, CIGAR_REP, SPLIT_REP, SPLIT_DUP) and with_end:
        # the coordinates are ONE read's junction, the most common (pos, end) pair: independent modes of pos and of
        # end can combine a CIGAR carrier's left-aligned start with a split read's right-aligned end
        pair = _mode(r.pos * (1 << 40) + int(r.end) for r in with_end)
        mode_start, mode_end = pair >> 40, pair & ((1 << 40) - 1)
        if prefer is not None:      # a junction the array could not move (_phase_extended); the vote is not the size
            mode_start, mode_end = prefer
        size = float(mode_end - mode_start + 1)      # the deleted / duplicated span IS the coordinates (1-based closed interval)
    else:
        mode_start, mode_end = _mode(r.pos for r in hi), _mode(r.end for r in hi)
        size = float(median(r.size for r in hi))
    ins_vals = [r.ins_size for r in hi if pd.notna(getattr(r, "ins_size", None))] or ins_vals
    seg_start = None
    if kind == SPLIT_DUP:
        segs = []
        for r in rows:
            pt = getattr(r, "partner", None)
            if isinstance(pt, str) and pt.startswith("seg:"):
                segs.append(int(pt[4:]))
        seg_start = min(segs) if segs else None
    fa = [int(v) for r in rows if pd.notna(v := getattr(r, "far_a", None))]
    fb = [int(v) for r in rows if pd.notna(v := getattr(r, "far_b", None))]
    far = (min(fa) if fa else None, max(fa) if fa else None, min(fb) if fb else None, max(fb) if fb else None)
    return Cluster(rows[0].contig, kind, int(rows[0].pos), int(rows[-1].pos), len(reads),
                   size, int(max(r.size for r in rows)),
                   float(median(ends)) if ends else None, float(median(ins_vals)) if ins_vals else None, reads,
                   round(median(vals), 4) if vals else None, round(min(vals), 4) if vals else None,
                   round(max(vals), 4) if vals else None,
                   mode_start, mode_end, seg_start, far=far)


def load_signals(path: str) -> pd.DataFrame:
    """Load a signals TSV; columns added over time (ins_size, identity, partner) are optional for older files."""
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
    cols = [c for c in COLS + ["junction_seq", "analysis_identity"] if c in header]     # junction_seq (DEL / REP rows only, ~2 % of rows) is loaded; clip_seq is not
    df = pd.read_csv(path, sep="\t", usecols=cols,
                     dtype={"contig": str, "pos": "int64", "end": "float64", "kind": str, "size": "int64",
                            "ins_size": "float64", "read_id": str, "strand": str, "mapq": "int32", "identity": "float64", "partner": str,
                            "junction_seq": str, "far_a": "float64", "far_b": "float64", "bounded": str, "anchored": str,
                            "analysis_identity": "float64"})
    for c in COLS:
        if c not in df.columns:
            df[c] = None
    return df


def analysis_identity(df: pd.DataFrame) -> Optional[float]:
    """The analysis identity the signals table was read at (`finddel signals --min-identity`, the column
    `analysis_identity` written by `signals.write_signals_tsv`), None for a table without it. Every stage that reads
    the BAM again applies the SA rules with it (`signals.junction_rules`, FP_CATALOG M122); one table, one value."""
    if "analysis_identity" not in df.columns:
        return None
    vals = df["analysis_identity"].dropna().unique()
    if len(vals) > 1:
        raise ValueError(f"signals table read at several analysis identities: {sorted(vals)}")
    return float(vals[0]) if len(vals) else None


NAME_COLS = ("contig", "partners", "refine_alt_contigs", "reads", "refine_read")
TEXT_COLS = ("closed_by",)   # labels: an all-empty column would load as float64 and refuse a later label


def load_candidates(path: str) -> pd.DataFrame:
    """Load a candidates / extended / refined table. The columns that hold bare contig or read
    names are forced to str: a purely numeric contig name ("20", human b37) is otherwise
    dtype-inferred as int64 and never matches the str names of the BAM / reference downstream
    (extend matched zero tails and crashed mappy; vcf dropped every row as "contig not in the
    reference"; PARTNER / ALT_CONTIGS / the row's reads were silently lost to isinstance(str)
    checks). Numeric inference stays for every other column."""
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
    dtype = {c: str for c in NAME_COLS + TEXT_COLS if c in header}
    return pd.read_csv(path, sep="\t", dtype=dtype, low_memory=False)


def big_events(df: pd.DataFrame, contig_len: dict[str, int], min_size: int = 10000, min_support: int = 2,
               tol: int = 1000, min_clip: int = 2000, clip_tol: int = 500, pair_window: int = 3000,
               edge_dist: int = 1000, min_clip_support: int = 1, wrap_frac: float = 0.8,
               signals_tsv: Optional[str] = None, bridge_pair_window: int = 20000,
               ref_fasta: Optional[str] = None, ref_index=None,
               fasta_out: Optional[str] = None, bam_path: Optional[str] = None,
               allele_identity: float = 0.98, threads: int = 1, profile: Optional[str] = None, pool=None) -> pd.DataFrame:
    """The candidate rows of a signals table (finddel/molecules.py, haplotype first, 2026-10-05).

    Every signal cluster (the clusterers of this module, unchanged) is a JUNCTION of breakends, never a typed
    event; junctions sharing a breakend are one group; the reads at a breakend are clustered into alleles by
    their far-side sequence and each allele's consensus is aligned to the reference once (haplotype.describe),
    the events of the path written by one convention (haplotype.events_from_path). `signals_tsv`: the table with
    sequences (`finddel signals --seq`), REQUIRED (tails, inserts, junction segments). `ref_fasta`: REQUIRED (the
    haplotypes are described against it); `ref_index` a RefIndex of it to share. `bam_path`: the reads' own
    windows come from the BAM when given, else from the signals table. `fasta_out`: every exported sequence
    (ALT alleles, PARTIAL consensus tails = the extension's seeds, FOREIGN walks). `threads`: worker processes for
    the breakend groups of each contig (molecules_from_junctions); the output does not depend on it. `profile`: a
    TSV path molecules_from_junctions appends its per-group profile rows to (`finddel big-events --profile`; the
    output does not depend on it either)."""
    from .molecules import junction_of, molecules_from_junctions
    if ref_index is None and ref_fasta:
        from .pair import RefIndex
        ref_index = RefIndex(ref_fasta)
    if ref_index is None:
        raise SystemExit("big-events: a reference is required (--ref): every candidate walk is a haplotype described "
                         "against it (finddel/molecules.py)")

    def edge(contig, a, b, size=0):
        """0 = interior, 1 = touches a contig end, 2 = deletion spanning most of the contig (circular wrap-around)."""
        L = contig_len.get(contig)
        if L is None:
            return 0
        if size and size > wrap_frac * L:
            return 2
        return int(a < edge_dist or b > L - edge_dist)

    big = df[df.kind.isin(BIG_KINDS + [SPLIT_INV_A, SPLIT_INV_B]) & (df["size"] >= min_size)].copy()
    big["family"] = big.kind.replace(CLUSTER_FAMILY)
    big = big.sort_values(["contig", "family", "pos"])
    # DEL / REP placements are merged by aligning reads (module comment at JUNCTION_KINDS): this needs the reads'
    # junction segments (signals TSV column junction_seq, `finddel signals --seq`). No fallback to a distance rule
    # (shuai, 2026-09-18).
    seq_families = (SPLIT_DEL, SPLIT_REP)
    seq_mode = bool(big.family.isin(seq_families).any())
    ref_seq = RefSeq(pysam_fasta(ref_fasta)) if ref_fasta else None
    seq_kinds = (CLIP_L, CLIP_R, CIGAR_INS, SPLIT_INS, CIGAR_REP, SPLIT_REP, SPLIT_DUP)
    seqs = load_seqs(signals_tsv, kinds=seq_kinds) if signals_tsv else seqs_from_frame(df, seq_kinds)
    stats = dict(placements=0, pairs=0, merged=0, untestable=0, array=0, phase=0)
    if seq_mode and "junction_seq" not in df.columns:
        raise SystemExit("big-events: deletion / replacement placements are merged by aligning reads; this needs the "
                         "junction_seq column of the signals TSV (rerun `finddel signals --seq` with this version)")
    ident_of: dict = {}
    if "identity" in df.columns:
        for row in df[df.identity.notna()].itertuples(index=False):
            ident_of.setdefault(row.read_id, float(row.identity))
    junctions: dict = {}
    for (contig, family), sub in big.groupby(["contig", "family"], sort=False):
        if family in (CIGAR_INS, SPLIT_INS):
            clusters = _cluster_ins(sub, tol, seqs.get(contig), ref_seq.seq(contig) if ref_seq is not None else None)
        elif family in seq_families:
            clusters, st = _cluster_del_by_sequence(_placements(sub, contig, family,
                                                                ref_seq if family == SPLIT_DEL else None),
                                                    ref=ref_seq if family == SPLIT_DEL else None, contig=contig)
            for k in stats:
                stats[k] += st[k]
        elif family in (SPLIT_INV_A, SPLIT_INV_B):
            clusters = _cluster_1d(sub, tol)
        else:
            clusters = _cluster_del(sub, tol)      # SPLIT_DUP: positional
        for c in clusters:
            kind = c.kind
            if kind == SPLIT_INS and c.med_size > 30000:
                continue                           # a split-read insertion is bounded by the read length
            if kind == SPLIT_DUP:
                L = contig_len.get(contig)
                s0 = c.mode_start if c.mode_start is not None else c.start
                e0 = c.mode_end if c.mode_end is not None else s0
                if L and e0 - s0 + 1 > wrap_frac * L:
                    continue                       # reads crossing the origin of a circular contig
            j = junction_of(contig, c, kind, edge, ident_of)
            if j is not None:
                junctions.setdefault(contig, []).append(j)
    if seq_mode:
        print(f"[big-events] DEL / REP placements {stats['placements']}, joined as blocks of one tandem array "
              f"{stats['array']}, overlapping pairs tested {stats['pairs']}, merged {stats['merged']}, "
              f"untestable {stats['untestable']} (no junction sequence), sized by the junction the array "
              f"could not move {stats['phase']}", file=sys.stderr)
    clips = df[df.kind.isin([CLIP_L, CLIP_R]) & (df["size"] >= min_clip)].sort_values(["contig", "kind", "pos"])
    for contig, sub in clips.groupby("contig", sort=False):
        cref = ref_seq.seq(contig) if ref_seq is not None else None
        for side, kind in (("R", CLIP_R), ("L", CLIP_L)):
            for c in _cluster_clips(sub[sub.kind == kind], side, seqs.get(contig), cref):
                if c.n >= min_clip_support:
                    j = junction_of(contig, c, kind, edge, ident_of)
                    if j is not None:
                        junctions.setdefault(contig, []).append(j)
    rows = []
    fa = open(fasta_out, "w") if fasta_out else None
    bam = pysam.AlignmentFile(bam_path) if bam_path else None
    sa_min_identity = analysis_identity(df)     # the read windows apply the SA rules signals applied (M122)
    if bam is not None and sa_min_identity is None:
        print("[big-events] the signals table carries no analysis_identity (written before 2026-10-09): the read "
              "windows apply no SA identity rule", file=sys.stderr)
    try:
        for contig in sorted(junctions):
            sig_c = df[df.contig == contig]
            rows += molecules_from_junctions(sig_c, junctions[contig], ref_index, ref_seq.seq(contig), seqs.get(contig, {}),
                                             edge, fa, min_support, clip_tol, pair_window, bridge_pair_window, bam=bam,
                                             allele_identity=allele_identity, log=lambda m: print(f"[big-events] {m}", file=sys.stderr),
                                             threads=threads, bam_path=bam_path, sa_min_identity=sa_min_identity,
                                             profile=profile, pool=pool)
    finally:
        if fa is not None:
            fa.close()
        if bam is not None:
            bam.close()
    for r in _xcontig_links(df, min_support, clip_tol):
        r["reads"] = ",".join(r.pop("_reads")[:MAX_READ_NAMES])
        rows.append(r)
    _hub(df, rows, tol, min_support)
    # a row without min_support reads of its own is no evidence (a molecule's event its reads hardly reach,
    # molecules.py's per-event attribution): it neither stays nor chains two insertion sites into one
    rows = [r for r in rows if r["support"] >= min_support
            or r["type"] not in ("INS", "INS_PAIR", "REP", "REP_PAIR", "CLIP_L_ONLY", "CLIP_R_ONLY", "INV", "XCTG_LINK", "DUP", "FOREIGN") + DEL_ROW_TYPES]
    # sites: insertion evidence within 200 bp is one site (the alleles are numbered per site)
    ins_types = ("INS", "INS_PAIR", "CLIP_L_ONLY", "CLIP_R_ONLY")
    by_c: dict = {}
    for r in rows:
        if r["type"] in ins_types:
            by_c.setdefault(r["contig"], []).append(r)
    for c, rs in by_c.items():
        rs.sort(key=lambda r: int(r["start"]))
        cur, last = None, None
        for r in rs:
            if cur is None or int(r["start"]) - last > 200:
                cur = f"{c}:{r['start']}"
            r["site_id"] = cur; last = int(r["start"])
    cols = ["contig", "start", "end", "type", "size", "ins_size", "support", "support_l", "support_r",
            "edge", "id_median", "id_min", "id_max", "partners", "inner", "reads",
            "status", "site_id", "allele", "hub", "hub_partners", "paired_by", "junction_r", "junction_l", "shared_free",
            "alt_seq", "path", "anchoring", "far_anchor", "source", "source_strand", "host_derived", "hap_group",
            "closed_by", "closure_reads"]
    for r in rows:
        for col in cols:
            r.setdefault(col, 0 if col in ("hub", "host_derived") else ("" if col not in ("junction_r", "junction_l") else None))
    out = pd.DataFrame(rows, columns=cols)
    out = out.sort_values(["edge", "support"], ascending=[True, False]).reset_index(drop=True)
    return _number_alleles(_drop_duplicate_allele_rows(out))


def _xcontig_links(df: pd.DataFrame, min_support: int, tol: int) -> list:
    """Breakpoints whose reads continue on other contigs (SPLIT_XCTG), clustered by breakpoint only: the same
    alternative allele is often split over several partner contigs, so partners are listed, not used as the key."""
    x = df[df.kind == SPLIT_XCTG].sort_values(["contig", "pos"])
    rows = []
    for contig, sub in x.groupby("contig", sort=False):
        for c in _cluster_1d(sub, tol):
            if c.n < min_support:
                continue
            members = sub[(sub.pos >= c.start) & (sub.pos <= c.stop)]
            per = collections.defaultdict(list)
            for p in members.partner:
                if isinstance(p, str):
                    f = p.split(":"); per[f[0]].append(int(f[1]))
            partners = sorted(per.items(), key=lambda kv: -len(kv[1]))[:5]
            rows.append(dict(contig=contig, start=c.start, end=c.stop, type="XCTG_LINK", size=0, ins_size=0,
                             support=c.n, support_l=c.n, support_r=0, edge=0,
                             id_median=c.id_median, id_min=c.id_min, id_max=c.id_max, _reads=list(c.reads),
                             partners=";".join(f"{k}:{int(sorted(v)[len(v)//2])}:{len(v)}" for k, v in partners)))
    return rows


def pysam_fasta(path: str):
    import pysam
    return pysam.FastaFile(path)


DEL_ROW_TYPES = ("BIG_SPLIT_DEL", "BIG_CIGAR_DEL", "DEL")

def _hub(df: pd.DataFrame, rows: list, tol: int, min_support: int, max_listed: int = 5) -> None:
    """Information only (shuai, 2026-09-18): how many OTHER distant loci the breakpoints of a two-coordinate event
    (DEL / REP / DUP / INV) are joined to by primary split reads. A deletion breakpoint normally joins one partner;
    susan 108_C 138525 joins 2471523 (the reported 2.3 Mb "deletion") and five further loci at MAPQ 60 while the
    interval keeps its depth - a rearrangement hub or assembly chimera point, not a loss of sequence. Read-level
    evidence cannot tell the two apart (a 10 kb deletion looks the same), so nothing is reclassified: `hub` counts
    partner groups (>= min_support reads, grouped within tol, the event's own partner excluded) and `hub_partners`
    lists up to five as pos:reads / contig:reads."""
    import numpy as np
    hosts = [r for r in rows if r["type"] in DEL_ROW_TYPES + ("REP", "DUP", "INV", "INV_JUNCTION")]
    if not hosts:
        return
    split = df[df.kind.isin([SPLIT_DEL, SPLIT_REP, SPLIT_DUP, SPLIT_INV_A, SPLIT_INV_B]) & df.end.notna()]
    xctg = df[df.kind == SPLIT_XCTG]
    by_contig = {}
    for contig in {h["contig"] for h in hosts}:
        s = split[split.contig == contig]
        x = xctg[xctg.contig == contig]
        by_contig[contig] = (s.sort_values("pos"), s.sort_values("end"), x.sort_values("pos"))
    for h in hosts:
        s_pos, s_end, x_pos = by_contig[h["contig"]]
        partners = []          # (coordinate, read_id) of junctions leaving one of the host's breakpoints elsewhere
        own = {h["start"]: h["end"], h["end"]: h["start"]}
        for bp in (h["start"], h["end"]):
            if len(s_pos):
                a, b = np.searchsorted(s_pos.pos.values, [bp - tol, bp + tol + 1])
                for r in s_pos.iloc[a:b].itertuples(index=False):
                    if abs(int(r.end) - own[bp]) > tol:
                        partners.append((int(r.end), r.read_id))
                a, b = np.searchsorted(s_end.end.values, [bp - tol, bp + tol + 1])
                for r in s_end.iloc[a:b].itertuples(index=False):
                    if abs(int(r.pos) - own[bp]) > tol:
                        partners.append((int(r.pos), r.read_id))
        groups = []
        for coord, read in sorted(set(partners)):
            if groups and coord - groups[-1][-1][0] <= tol:
                groups[-1].append((coord, read))
            else:
                groups.append([(coord, read)])
        found = []
        for g in groups:
            reads = {rd for _, rd in g}
            if len(reads) >= min_support:
                found.append((len(reads), f"{g[len(g) // 2][0]}:{len(reads)}"))
        if len(x_pos):
            per = collections.defaultdict(set)
            for bp in (h["start"], h["end"]):
                a, b = np.searchsorted(x_pos.pos.values, [bp - tol, bp + tol + 1])
                for r in x_pos.iloc[a:b].itertuples(index=False):
                    if isinstance(r.partner, str):
                        per[r.partner.split(":")[0]].add(r.read_id)
            found += [(len(v), f"{k}:{len(v)}") for k, v in per.items() if len(v) >= min_support]
        h["hub"] = len(found)
        h["hub_partners"] = ";".join(t for _, t in sorted(found, key=lambda kv: -kv[0])[:max_listed])


def _same_size(a: int, b: int, min_diff: int = 50, frac: float = 0.10) -> bool:
    return abs(a - b) <= max(min_diff, frac * min(a, b))


def contig_lengths_from_bam(bam_path: str) -> dict[str, int]:
    import pysam
    with pysam.AlignmentFile(bam_path, "rb") as b:
        return dict(zip(b.references, b.lengths))


def write_partial(fa, out: pd.DataFrame, i, r_tails: dict, l_tails: dict) -> list[int]:
    """Write the known parts of an unresolved insertion / breakpoint: per side, one representative (longest) novel
    tail per allele, alleles = clusters of same-side tails that agree over their shared length (reference flank
    already trimmed). Header: '>contig:start-end TYPE PARTIAL side=R|L allele=k/n reads=m len=N read=ID'.
    Side R = sequence leaving the reference at start; side L = sequence entering the reference at end.
    These records are never used as a VCF ALT allele. Returns [n_alleles_R, n_alleles_L]."""
    from .bridge import cluster_tails
    c, st, en, t = out.at[i, "contig"], out.at[i, "start"], out.at[i, "end"], out.at[i, "type"]
    n_alleles = []
    for side, tails in (("R", r_tails), ("L", l_tails)):
        if not tails:
            n_alleles.append(0)
            continue
        clusters = cluster_tails(tails, side)
        n_alleles.append(len(clusters))
        if fa is None:
            continue
        for k, cl in enumerate(clusters, 1):
            rid = cl[0]; seq = tails[rid]
            fa.write(f">{c}:{st}-{en} {t} PARTIAL side={side} allele={k}/{len(clusters)} reads={len(cl)} len={len(seq)} read={rid}{confseq.conf_word(seq)}\n{seq}\n")
    return n_alleles


def _drop_duplicate_allele_rows(out: pd.DataFrame) -> pd.DataFrame:
    """One allele, one row (M66, HG002 chr20-22: 39 byte-identical duplicate records). A read's exact insert can be
    collected by TWO rows: it is in both rows' read lists (clip absorption and junction sharing put one read into
    several rows by design), or a neighbouring row of similar size takes it through the length gate as a shifted
    read. Each row's split then writes the allele AT ITS OWN READS' POSITION (round 18 (b)), so the two copies are
    byte-identical - same position, same sequence, same reads - one claim printed twice, as allele k/n of two
    different sites 200-1,100 bp apart in a VNTR (chr21 47217692: allele 5/6 of site 47217168 AND allele 3/5 of
    site 47218278, the same two reads). The copy whose site junction is nearest to the allele's own position keeps
    the row; identical claims of the same evidence are one record."""
    if not len(out) or "alt_seq" not in out.columns:
        return out
    ins = out[(out["type"] == "INS") & (out["alt_seq"].astype(str) != "") & (out["reads"].astype(str) != "")]
    drop = []
    read_key = ins["reads"].astype(str).map(lambda s: ",".join(sorted(s.split(","))))
    for _, idx in ins.groupby([ins.contig.astype(str), ins.start.astype(int), ins.alt_seq.astype(str),
                               read_key]).groups.items():
        if len(idx) < 2:
            continue

        def site_dist(j):
            s = str(out.at[j, "site_id"] or "")
            try:
                return abs(int(s.rsplit(":", 1)[1]) - int(out.at[j, "start"]))
            except (IndexError, ValueError):
                return 0
        keep = min(idx, key=lambda j: (site_dist(j), j))
        drop += [j for j in idx if j != keep]
    if drop:
        print(f"bridge: {len(drop)} duplicate allele row(s) dropped (same position, sequence and reads under "
              f"two sites)", file=sys.stderr)
        out = out.drop(index=drop)
    return out


def _number_alleles(out: pd.DataFrame) -> pd.DataFrame:
    """allele = k/n over the INS rows of each site (n > 1 only); other rows of the site carry ''."""
    if "site_id" not in out.columns:
        return out
    out = out.reset_index(drop=True)
    # tables read back from TSV carry these as float NaN columns: make them text before assigning labels
    for col in ("site_id", "allele", "status", "reads"):
        if col in out.columns:
            out[col] = out[col].astype(object).where(out[col].notna(), "")
    for site, idx in out.groupby("site_id").groups.items():
        if not isinstance(site, str) or not site:
            continue
        ins_idx = [j for j in idx if out.at[j, "type"] == "INS"]
        n = len(ins_idx)
        for k, j in enumerate(sorted(ins_idx, key=lambda j: -int(out.at[j, "support"])), 1):
            out.at[j, "allele"] = f"{k}/{n}" if n > 1 else ""
        for j in idx:
            if j not in ins_idx:
                out.at[j, "allele"] = ""
    return out


def _unproven_copy(seq: str, r_tails: dict, l_tails: dict, crossing: Optional[dict], ref, contig: str, left_end: int,
                   right_start: int) -> str:
    """M57 at the candidates stage (2026-09-26): a sequence joined from an R and an L tail by their overlap is no more
    proven than one joined by two walks, so the rule of the extension applies (`extend.unproven_self_copy`): when it
    holds a direct copy of itself whose number no read proves, the tails are not bridged here (the repeat arena's A2,
    af1.0_s1 372051: two tails joined inside the 6 kb unit gave 17,993 bp, two units of three). The reads are what
    the site's reads are shown by their alignments to contain: a clip read is placed at its junction by its aligned
    block, so an R tail is read as the host flank's last `anchor` bases + the tail and an L tail as the tail + the
    host flank's first bases (a crossing read likewise on both sides). The extension tests the copy again at its own
    bridge with the whole pool. Host flanks: reference [.., left_end) and [right_start, ..), 0-based. Returns the
    refusal note, or ''."""
    if ref is None:
        return ""
    from .extend import unproven_self_copy
    anchor = 500                                   # unproven_self_copy's min_flank: the most of a flank a stretch holds
    fl = ref._seq(contig, max(0, left_end - 2000), left_end) or ""
    fr = ref._seq(contig, right_start, right_start + 2000) or ""
    reads = {f"R:{k}": fl[-anchor:] + v for k, v in r_tails.items()}
    reads.update({f"L:{k}": v + fr[:anchor] for k, v in l_tails.items()})
    reads.update({f"X:{k}": fl[-anchor:] + v[1] + fr[:anchor] for k, v in (crossing or {}).items()})
    sc = unproven_self_copy(seq, reads, fl, fr)
    return "" if sc is None else f"{sc[0]}: not bridged here"

