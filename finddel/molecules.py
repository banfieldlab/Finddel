"""Candidate walks from reads (haplotype first, 2026-10-05; shuai: "候选 walk 从 read 里来，不从信号种类里来").

Before this module big-events READ the aligner's representation of a read as the event: a jump back was a tandem
duplication, a far split a deletion, a block placed elsewhere a paste, an insert whose prefix matched the left
flank an array expansion, and a dozen rules (the absorb passes, the re-entry landing, the decomposition of a
replacement, the bounded-block rule, the translocation pass) each read one partial view of the reads and
corrected one wrong reading. Here the reads are the only source: every junction cluster of signals.py (the
clusterers are unchanged, they are not typed any more) is a BREAKEND GROUP - every signal kind that touches the
same breakend together - whose reads' windows are clustered into alleles by their far-side sequence, each
allele's haplotype is the CONSENSUS of its reads (haplotype.consensus_at), that haplotype is aligned to the
reference ONCE (haplotype.describe) and its type, position, ALT and host-derived material follow from the path
by ONE convention (haplotype.events_from_path). A two-sided path is a record; its two breakends' other alleles
whose consensus lies inside it join it (what the absorb passes did, now by the whole haplotype); a one-sided path
is paired with a one-sided path of the other side by sequence (bridge.bridge_tails on the consensus tails, an
overlap inside a repeat copy refused, a self-copy no read proves refused: M57), or closed by one read of its own
that re-enters the host when most tails fit that read (a crossing read), else nominated by distance for the
extension (an INS_PAIR / REP_PAIR row whose walks must join the two junctions), else reported as the one-sided
breakpoint it is, with its consensus tail as the PARTIAL seed. A path anchored in host at neither end is a
FOREIGN row: never a record, exported so the junction graph (finddel/graph.py) can give it the reads it explains.

Conventions. A breakend is (0-based junction index, side): the index is the reference position the junction lies
before (between index - 1 and index), 'R' = the host continues on the LEFT of it (a carrier is clipped on its
right there), 'L' = on the right. A clip cluster at the 1-based last aligned base p is (p, 'R'); at the 1-based
first aligned base p it is (p - 1, 'L'); a deletion / replacement of 1-based s..e is (s - 1, 'R') and (e, 'L');
an insertion after 1-based base s is (s, 'R') and (s, 'L'); a tandem-duplication junction of 1-based s..e is
(e, 'R') and (s - 1, 'L'); an inversion's junction A (1-based first inverted base s) is (s - 1, 'R'), its
junction B (1-based last inverted base e) is (e, 'L').

Without a BAM (unit tests, an old run) a read's window is rebuilt from the signals table: the reference flank and
the signal's own sequence (clip_seq / insert / the reference across a deletion); with the BAM it is the read.
"""
from __future__ import annotations

import hashlib
import os
import resource
import time
from dataclasses import dataclass, field, replace
from statistics import median
from typing import Optional

import pandas as pd

from . import confseq
from .bridge import bridge_tails, cluster_tails, error_budget, material_budget, _tail_matches
from .pool import overlap_is_shared
from .candidates import CLUSTER_FAMILY as _FAMILY
from .haplotype import (FLANK, consensus_at, describe, event_reads, events_from_path, homology_split, junction_rank,
                        junction_reads, junction_representative, junction_window, material_vote, prefetch_consensus,
                        meeting_reads, place_reads, read_windows,
                        rows_from_path, revcomp, shared_segment, _seq_id)
from .signals import (junction_rules, CIGAR_DEL, CIGAR_INS, CIGAR_REP, CLIP_L, CLIP_R, REP_MIN, SPLIT_DEL, SPLIT_DUP, SPLIT_INS,
                      SPLIT_INV_A, SPLIT_INV_B, SPLIT_REP)

MAX_WINDOW_READS = 40      # reads per breakend taken from the BAM (deterministic by sha1 of the name)
MAX_CONSENSUS_READS = 12   # the longest reads of an allele abpoa sees
MAX_READ_NAMES = 50
CROSSING_TRIES = 5         # reads of a one-sided allele tried as its own crossing read, longest first

# ------------------------------------------------------------------------------- big-events --profile (2026-10-12)
# One row per breakend group (written by molecules_from_junctions in group order, the workers return theirs) plus
# footer rows for the parent-only phases: the phase walls of Walker.group, the counters haplotype.PROF / pair.PROF
# collect (abpoa MSAs and their bases, describe calls, junction-window outcomes, seq_is_repeat calls), the group's
# size and this process's peak RSS (RUSAGE_SELF) and its children's (RUSAGE_CHILDREN = the largest abpoa). Pure
# instrumentation: `_PROF` is None when off and every hook is a counter or a clock read; no output path reads them.
PROFILE_COLUMNS = ("contig", "group", "n_breakends", "n_junctions", "n_reads", "n_reads_below_identity", "n_alleles",
                   "n_alleles_1read", "n_split_landing", "n_msa", "msa_bases", "msa_bases_whole", "n_sides",
                   "n_sides_windowed", "n_sides_refused_parts", "n_sides_refused_block", "n_sides_refused_marks",
                   "n_sides_refused_beyond", "n_sides_voted_beyond", "n_describe", "n_crossing_describe",
                   "n_seq_is_repeat", "n_seq_is_repeat_miss", "wall_fetch", "wall_allele_clusters",
                   "wall_junction_window", "wall_consensus", "wall_split_landing", "wall_walk", "wall_rows",
                   "wall_total", "worker_pid", "worker_maxrss_kb", "children_maxrss_kb")
_PROF: Optional[dict] = None          # the current group's row while a group runs with profiling on
_PROF_IDENTITY: Optional[float] = None   # the analysis identity (n_reads_below_identity)


def _pt() -> float:
    """A clock read for a phase wall (0.0 when profiling is off: the subtraction is never recorded then)."""
    return time.perf_counter() if _PROF is not None else 0.0


def _prof_add(phase: str, t0: float) -> None:
    if _PROF is not None:
        _PROF["wall_" + phase] = _PROF.get("wall_" + phase, 0.0) + time.perf_counter() - t0


def _prof_inc(key: str, n: int = 1) -> None:
    if _PROF is not None:
        _PROF[key] = _PROF.get(key, 0) + n


def _prof_begin(contig: str, g: "Group") -> None:
    """Start the profile row of one breakend group: the counters of haplotype / pair reset (one group runs at a time
    in a process; prefetch_consensus' helper threads belong to the same group)."""
    global _PROF
    from . import haplotype, pair
    haplotype._prof_reset()
    pair.PROF.update(seq_is_repeat=0, seq_is_repeat_miss=0)
    _PROF = {"contig": contig, "group": f"{g.breakends[0][0]}{g.breakends[0][1]}" if g.breakends else "",
             "n_breakends": len(g.breakends), "n_junctions": len(g.junctions), "n_alleles": 0, "n_alleles_1read": 0,
             "n_split_landing": 0, "n_crossing_describe": 0, "_t0": time.perf_counter()}


def _prof_end(windows: dict, ident_of: dict) -> dict:
    """Finish the group's row (the window census, the module counters, the process's RSS); profiling off again."""
    global _PROF
    from . import haplotype, pair
    r = _PROF
    _PROF = None
    H, P = haplotype.PROF, pair.PROF
    names = {n for w in windows.values() for n in w}
    r["n_reads"] = sum(len(w) for w in windows.values())
    r["n_reads_below_identity"] = ("" if _PROF_IDENTITY is None else
                                   sum(1 for n in names if ident_of.get(n) is not None and ident_of[n] < _PROF_IDENTITY))
    r.update(n_msa=H["msa"], msa_bases=H["msa_bases"], msa_bases_whole=H["msa_bases_whole"], n_sides=H["window_sides"],
             n_sides_windowed=H["window_windowed"], n_sides_refused_parts=H["window_refused_parts"],
             n_sides_refused_block=H["window_refused_block"], n_sides_refused_marks=H["window_refused_marks"],
             n_sides_refused_beyond=H["window_refused_beyond"], n_sides_voted_beyond=H["window_voted"],
             n_describe=H["describe"], n_seq_is_repeat=P["seq_is_repeat"], n_seq_is_repeat_miss=P["seq_is_repeat_miss"],
             wall_total=time.perf_counter() - r.pop("_t0"), worker_pid=os.getpid(),
             worker_maxrss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             children_maxrss_kb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return r


def _prof_parent_row(contig: str, phase: str, wall: float) -> dict:
    """A footer row of a parent-only phase (the whole-stage rows are the CLI's)."""
    return {"contig": contig, "group": "#" + phase, "wall_total": wall, "worker_pid": os.getpid(),
            "worker_maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "children_maxrss_kb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}


def write_profile_rows(path: str, rows: list) -> None:
    """Append `rows` (dicts over PROFILE_COLUMNS; a missing value is empty) to the profile TSV; walls in seconds
    with 3 decimals. The CLI writes the header when it opens the file."""
    with open(path, "a") as fh:
        for r in rows:
            vals = []
            for c in PROFILE_COLUMNS:
                v = r.get(c, "")
                vals.append(f"{v:.3f}" if isinstance(v, float) else str(v))
            fh.write("\t".join(vals) + "\n")


def _prof_total_row(contig: str, rows: list) -> dict:
    """The sum of the group rows (walls and counts; RSS the maximum)."""
    tot = {"contig": contig, "group": "#groups_total"}
    for c in PROFILE_COLUMNS[2:]:
        vals = [r[c] for r in rows if isinstance(r.get(c), (int, float))]
        if not vals:
            continue
        tot[c] = max(vals) if c in ("worker_pid", "worker_maxrss_kb", "children_maxrss_kb") else sum(vals)
    tot["worker_pid"] = len({r.get("worker_pid") for r in rows})      # processes that ran groups
    return tot


@dataclass
class Junction:
    contig: str
    kind: str
    breakends: list                      # [(0-based junction index, side)]
    reads: list
    ident: tuple = (None, None, None)    # (median, min, max) alignment identity of the reads
    edge: int = 0
    seg: Optional[tuple] = None          # (1-based start, 1-based end, insert) of the signal cluster


@dataclass
class Group:
    contig: str
    breakends: list                      # [(index, side)] distinct, sorted
    junctions: list = field(default_factory=list)
    reads: list = field(default_factory=list)


@dataclass
class Allele:
    contig: str
    pos: int                             # the breakend's junction index
    side: str
    reads: list                          # read names, longest window first
    windows: dict                        # name -> (sequence, junction index)
    cons: str = ""
    jc: int = 0
    ident: tuple = (None, None, None)
    path: object = None
    events: list = field(default_factory=list)
    by: str = "junction_consensus"
    note: str = ""
    used: bool = False
    far: Optional[tuple] = None          # (breakend, k): the k-th far-material cluster of that breakend (alleles_at)

    @property
    def tail(self) -> str:
        return self.cons[self.jc:] if self.side == "R" else self.cons[:self.jc]

    @property
    def expect(self) -> int:
        """The 1-based junction base `describe` expects the host anchor at (R: the last host base; L: the first)."""
        return self.pos if self.side == "R" else self.pos + 1


def junction_of(contig: str, c, kind: str, edge_fn, ident_of: dict) -> Optional[Junction]:
    """A signal cluster as a junction of breakends (module docstring)."""
    if c.n == 0:
        return None
    reads = list(c.reads)
    vals = [ident_of[r] for r in reads if ident_of.get(r) is not None]
    ident = (round(median(vals), 4), round(min(vals), 4), round(max(vals), 4)) if vals else (c.id_median, c.id_min, c.id_max)
    s = c.mode_start if c.mode_start is not None else c.start
    e = c.mode_end if c.mode_end is not None else (int(c.med_end) if c.med_end is not None else s)
    if kind in (CIGAR_DEL, SPLIT_DEL, CIGAR_REP, SPLIT_REP):
        bes, seg, ed = [(s - 1, "R"), (e, "L")], (s, e, ""), edge_fn(contig, s, e, e - s + 1)
    elif kind in (CIGAR_INS, SPLIT_INS):
        bes, seg, ed = [(s, "R"), (s, "L")], (s, s, ""), edge_fn(contig, s, s)
    elif kind == SPLIT_DUP:
        bes, seg, ed = [(e, "R"), (s - 1, "L")], (s, e, ""), edge_fn(contig, s, e)
    elif kind == SPLIT_INV_A:
        bes, seg, ed = [(s - 1, "R")], (s, e, ""), edge_fn(contig, s, e)
    elif kind == SPLIT_INV_B:
        bes, seg, ed = [(e, "L")], (s, e, ""), edge_fn(contig, s, e)
    elif kind == CLIP_R:
        bes, seg, ed = [(c.stop, "R")], (c.stop, c.stop, ""), edge_fn(contig, c.stop, c.stop)
    elif kind == CLIP_L:
        bes, seg, ed = [(c.start - 1, "L")], (c.start, c.start, ""), edge_fn(contig, c.start, c.start)
    else:
        return None
    return Junction(contig, kind, bes, reads, ident, ed, seg)


def group_junctions(junctions: list, tol: int = REP_MIN) -> list:
    """Junctions sharing a breakend within `tol` (either side) are one group: a CLIP_R at p, a SPLIT_DEL leaving at
    p and a CIGAR_INS at p are evidence about one place."""
    if not junctions:
        return []
    par = list(range(len(junctions)))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    pts = sorted((p, k) for k, j in enumerate(junctions) for p, _ in j.breakends)
    for (p1, k1), (p2, k2) in zip(pts, pts[1:]):
        if p2 - p1 <= tol:
            par[find(k1)] = find(k2)
    groups: dict = {}
    for k, j in enumerate(junctions):
        groups.setdefault(find(k), []).append(j)
    out = []
    for members in groups.values():
        # one breakend per (side, position cluster): the most common position of each side's chain
        by_side: dict = {}
        for j in members:
            for p, side in j.breakends:
                by_side.setdefault(side, []).append((p, len(j.reads)))
        bes = []
        for side, pts_ in by_side.items():
            pts_.sort()
            chain = [pts_[0]]
            for p, n in pts_[1:]:
                if p - chain[-1][0] <= tol:
                    chain.append((p, n))
                else:
                    bes.append((_mode(chain), side)); chain = [(p, n)]
            bes.append((_mode(chain), side))
        reads = list(dict.fromkeys(r for j in members for r in j.reads))
        out.append(Group(members[0].contig, sorted(set(bes)), members, reads))
    return sorted(out, key=lambda g: g.breakends[0][0])


def _mode(chain: list) -> int:
    w: dict = {}
    for p, n in chain:
        w[p] = w.get(p, 0) + n
    best = max(w.values())
    return min(p for p, n in w.items() if n == best)


# -------------------------------------------------------------------------------------------- read windows
def _cap(names: list, cap: int) -> list:
    if len(names) <= cap:
        return names
    return sorted(names, key=lambda n: hashlib.sha1(n.encode()).hexdigest())[:cap]


def windows_from_bam(bam, contig: str, pos: int, side: str, cap: int = MAX_WINDOW_READS, fetch=None,
                     gap_rules: Optional[dict] = None) -> tuple:
    """The reads whose own alignment has a discontinuity at the breakend (haplotype.read_windows; `pos` is the
    0-based junction index, read_windows takes the 1-based last aligned base for R and first aligned base for L):
    ({read: (sequence, junction index)}, {read: the read's own junction index on the reference}, {the reads whose
    alignment there is placed at MAPQ >= min_mapq}: `_placed_here`)."""
    w = read_windows(bam, contig, pos if side == "R" else pos + 1, side, with_ref=True, fetch=fetch, gap_rules=gap_rules)
    keep = _cap(sorted(w), cap)
    mq = _min_mapq(gap_rules)
    return ({n: (w[n][0], w[n][1]) for n in keep}, {n: (w[n][2] if side == "R" else w[n][2] - 1) for n in keep},
            {n for n in keep if w[n][3] >= mq})


def _min_mapq(gap_rules: Optional[dict]) -> int:
    from .haplotype import MIN_MAPQ
    return (gap_rules or {}).get("min_mapq", MIN_MAPQ)


def _placed_here(cl: list, placed: Optional[set]) -> bool:
    """Does one read of `cl` show the junction at this breakend, i.e. is its alignment there placed by the aligner
    (MAPQ >= min_mapq)? `placed` None = every read is (windows rebuilt from the signals table, whose rows obey rule A
    already). signals.py's rule A (M01): a placement the aligner declares arbitrary - one copy of a sequence the
    assembly holds more than once - defines no junction. A read placed so may be one of a molecule's reads (its
    sequence clusters with the reads that ARE placed here, as the extension recruits pool reads by sequence), but
    reads placed so cannot make an allele at this breakend on their own: susan 4_C's breakend groups at element
    copies' ends (a 1-read CIGAR insertion at 316962, a clip pile at 524816, a CIGAR insertion at 698149) collected
    22 of 23 / 39 of 55 / 40 of 42 windows from MAPQ 0-1 placements of the element; reads [copy][unique host far
    away] formed alleles, describe forced the copy as the host anchor at the group's expected junction, and three
    612-869 kb deletions printed PASS (FP_CATALOG M72's haplotype-first form, M119)."""
    return placed is None or any(n in placed for n in cl)


def _own_breakends(row) -> list:
    """The breakends [(0-based junction index, side)] a read's OWN signal row writes (module docstring conventions)."""
    k, p = row.kind, int(row.pos)
    e = int(row.end) if pd.notna(row.end) else p
    if k == CLIP_R:
        return [(p, "R")]
    if k == CLIP_L:
        return [(p - 1, "L")]
    if k in (CIGAR_INS, SPLIT_INS):
        return [(p, "R"), (p, "L")]
    if k in (CIGAR_DEL, SPLIT_DEL, CIGAR_REP, SPLIT_REP):
        return [(p - 1, "R"), (e, "L")]
    if k == SPLIT_DUP:
        return [(e, "R"), (p - 1, "L")]
    if k == SPLIT_INV_A:
        return [(p - 1, "R")]
    if k == SPLIT_INV_B:
        return [(e, "L")]
    return []


class _SigRow:
    """The fields of a signal row `_own_breakends` reads."""
    __slots__ = ("kind", "pos", "end")

    def __init__(self, kind, pos, end):
        self.kind, self.pos, self.end = kind, pos, end


class SignalsByRead:
    """The signal rows of each read, for the per-read lookups of `_add_cluster_reads_from_bam`: the row of a read's
    family nearest a cluster's start. The table was filtered with two boolean masks, an abs and an argsort per read
    (six pandas operations, ~5 ms each read: 11 of 13.5 s of `_add_cluster_reads_from_bam` on stress_circle s1's
    2,112 cluster reads, 2026-10-08); the rows, their order and the argsort are numpy's on the same arrays, so the
    chosen row is the same, ties included (`pandas.Series.argsort` is numpy's quicksort argsort of the values)."""

    def __init__(self, sig: pd.DataFrame):
        import numpy as np
        self.sig = sig
        self.ix = sig.groupby("read_id", sort=False).indices if len(sig) else {}
        self.kind = sig["kind"].to_numpy() if len(sig) else None
        self.pos = sig["pos"].to_numpy() if len(sig) else None
        self.end = sig["end"].to_numpy() if "end" in sig.columns and len(sig) else None
        # the numpy path computes what the pandas path does only for plain numeric arrays
        self.fast = len(sig) > 0 and self.pos.dtype.kind in "iuf" and (self.end is None or self.end.dtype.kind in "iuf")

    def nearest(self, read: str, fam: set, s):
        """The row of `read` whose kind is in `fam` nearest `s` (first by the argsort), or None."""
        import numpy as np
        if not self.fast:
            sig = self.sig
            rows = sig[(sig.read_id == read) & sig.kind.isin(fam)]
            return rows.iloc[(rows.pos - s).abs().argsort().iloc[0]] if len(rows) else None
        ix = self.ix.get(read)
        if ix is None:
            return None
        ix = ix[[k in fam for k in self.kind[ix]]]
        if not len(ix):
            return None
        # pandas' argsort (nargsort) sorts the non-NaN distances alone and appends the NaN rows in table order: an
        # np.argsort over the whole array would quicksort a different array and could order equal distances
        # differently, so a NaN pos is set aside explicitly, the same way
        d = np.abs(self.pos[ix] - s)
        nan = np.isnan(d) if d.dtype.kind == "f" else None
        if nan is not None and nan.any():
            keep = ix[~nan]
            i = keep[np.argsort(d[~nan], kind="quicksort")[0]] if len(keep) else ix[nan][0]
        else:
            i = ix[np.argsort(d, kind="quicksort")[0]]
        return _SigRow(self.kind[i], self.pos[i], self.end[i] if self.end is not None else float("nan"))


def _add_cluster_reads_from_bam(windows: dict, own: dict, bam, group: Group, sig: pd.DataFrame, cap: int = MAX_WINDOW_READS,
                                fetch=None, gap_rules: Optional[dict] = None, by_read: Optional[SignalsByRead] = None,
                                placed: Optional[dict] = None) -> None:
    """A junction cluster's own reads, each fetched at ITS OWN breakend: inside a tandem array the aligner writes one
    deletion's reads all over the array (grid v3: 17 reads of one 300 bp deletion at 17 offsets over 3.3 kb), the
    clusterer joins them by their canonical placement, and a fetch by position around the group's breakend (CLIP_TOL)
    saw only the reads written near it (2 of 7, 2026-10-05). Each read is assigned to the group's breakend of its
    side; a read already there keeps its window."""
    by_read = by_read if by_read is not None else SignalsByRead(sig)
    for j in group.junctions:
        fam = {j.kind} | {k for k, v in _FAMILY.items() if v == _FAMILY.get(j.kind, j.kind)} | {_FAMILY.get(j.kind, j.kind)}
        names = _cap(list(dict.fromkeys(j.reads)), cap)
        for r in names:
            row = by_read.nearest(r, fam, j.seg[0])
            if row is None:
                continue
            for p, side in _own_breakends(row):
                gs = [b for b in group.breakends if b[1] == side]
                if not gs:
                    continue
                be = min(gs, key=lambda b: abs(b[0] - p))
                if r in windows.setdefault(be, {}):
                    continue
                w = read_windows(bam, group.contig, p if side == "R" else p + 1, side, names={r}, with_ref=True, fetch=fetch,
                                 gap_rules=gap_rules)
                if r in w:
                    windows[be][r] = (w[r][0], w[r][1])
                    own.setdefault(be, {})[r] = w[r][2] if side == "R" else w[r][2] - 1
                    if placed is not None and w[r][3] >= _min_mapq(gap_rules):
                        placed.setdefault(be, set()).add(r)


def windows_from_signals(group: Group, sig: pd.DataFrame, seqs: dict, ref: str, flank: int = FLANK,
                         own: Optional[dict] = None) -> dict:
    """{breakend: {read: (window, junction index)}} rebuilt from the signals table: the reference flank on the host
    side and the signal's own far-side sequence (a clip's tail, an insertion's insert, the reference across a
    deletion / after a duplication's re-entry, the inverted segment of an inversion junction). `own`, when given,
    receives {breakend: {read: the read's own junction index}} (the base its window's junction index stands for)."""
    out: dict = {be: {} for be in group.breakends}
    mine: dict = {be: {} for be in group.breakends}
    L = len(ref)

    def ref_(a, b):
        return ref[max(a, 0):min(b, L)]

    def be_of(be):
        """The group's breakend a junction's own breakend belongs to (the group chose the chain's mode)."""
        p, side = be
        return min((g for g in group.breakends if g[1] == side), key=lambda g: abs(g[0] - p))
    # every primary clip AT a breakend's position is a read of that junction, in a cluster or below min_clip (a
    # 290 bp clip at an allele's junction shares it, round 18)
    for p, side in group.breakends:
        kind = CLIP_R if side == "R" else CLIP_L
        pos1 = p if side == "R" else p + 1
        for row in sig[(sig.kind == kind) & (sig.pos == pos1)].itertuples(index=False):
            t = seqs.get((row.read_id, kind, pos1)) or ""
            if not t:
                continue
            if side == "R":
                left = ref_(pos1 - flank, pos1); out[(p, side)].setdefault(row.read_id, (left + t, len(left)))
            else:
                out[(p, side)].setdefault(row.read_id, (t + ref_(pos1 - 1, pos1 - 1 + flank), len(t)))
            mine[(p, side)].setdefault(row.read_id, p)
    for j in group.junctions:
        s, e, _ = j.seg
        bes = [be_of(be) for be in j.breakends]
        # a cluster holds every member of its family (candidates.CLUSTER_FAMILY: one deletion written as a CIGAR D by
        # some reads and as a split by others, 543_C), labelled by the majority: each read's window is rebuilt from
        # ITS OWN signal, the one of the family nearest the cluster (until 2026-10-05 the lookup took the label's
        # kind only and the minority's reads were silently dropped)
        fam = {j.kind} | {k for k, v in _FAMILY.items() if v == _FAMILY.get(j.kind, j.kind)} | {_FAMILY.get(j.kind, j.kind)}
        for r in j.reads:
            rows = sig[(sig.read_id == r) & sig.kind.isin(fam)]
            if not len(rows):
                continue
            row = rows.iloc[(rows.pos - s).abs().argsort().iloc[0]]
            k = row.kind
            if k == CLIP_R:
                p = int(row.pos); t = seqs.get((r, k, p)) or ""
                if t:
                    left = ref_(p - flank, p); out[bes[0]][r] = (left + t, len(left))
            elif k == CLIP_L:
                p = int(row.pos); t = seqs.get((r, k, p)) or ""
                if t:
                    out[bes[0]][r] = (t + ref_(p - 1, p - 1 + flank), len(t))
            elif k in (CIGAR_INS, SPLIT_INS):
                p = int(row.pos); ins = seqs.get((r, k, p)) or ""
                if ins:
                    left = ref_(p - flank, p); w = (left + ins + ref_(p, p + flank), len(left))
                    for be in bes:
                        out[be][r] = w
            elif k in (CIGAR_DEL, SPLIT_DEL, CIGAR_REP, SPLIT_REP):
                ps, pe = int(row.pos), int(row.end) if pd.notna(row.end) else e
                ins = seqs.get((r, k, ps)) or "" if k in (CIGAR_REP, SPLIT_REP) else ""
                left = ref_(ps - 1 - flank, ps - 1); w = (left + ins + ref_(pe, pe + flank), len(left))
                for be in bes:
                    out[be][r] = w
            elif k == SPLIT_DUP:
                ps, pe = int(row.pos), int(row.end) if pd.notna(row.end) else e
                ins = seqs.get((r, k, ps)) or ""
                left = ref_(pe - flank, pe); w = (left + ins + ref_(ps - 1, ps - 1 + flank), len(left))
                for be in bes:
                    out[be][r] = w
            elif k == SPLIT_INV_A:
                ps, pe = int(row.pos), int(row.end) if pd.notna(row.end) else e
                left = ref_(ps - 1 - flank, ps - 1); seg = revcomp(ref_(ps - 1, pe))
                out[bes[0]][r] = (left + seg[:flank], len(left))
            elif k == SPLIT_INV_B:
                ps, pe = int(row.pos), int(row.end) if pd.notna(row.end) else e
                seg = revcomp(ref_(ps - 1, pe))[-flank:]
                out[bes[0]][r] = (seg + ref_(pe, pe + flank), len(seg))
            for p_own, side_own in _own_breakends(row):
                b = be_of((p_own, side_own))
                if r in out.get(b, {}):
                    mine[b][r] = p_own
    if own is not None:
        for b, d in mine.items():
            own.setdefault(b, {}).update(d)
    return out


# --------------------------------------------------------------------------------------------- alleles
def alleles_at(contig: str, be: tuple, windows: dict, ident_of: dict, allele_identity: float = 0.98,
               min_support: int = 2, own: Optional[dict] = None) -> list:
    """The alleles of one breakend: its reads clustered by their far-side sequence (`bridge.cluster_tails`: two reads
    of one element differ by their errors, two elements from their first divergent base), then each cluster by its
    NEAR side the same way: one allele is one molecule, so its reads agree on both sides of the junction (a foreign
    genome sharing [tail | flank | copy] and a host carrier of the same tail part where the foreign reads leave the
    host, M38 / M59; a carrier with a second event beside the junction is another haplotype). Each allele's
    haplotype is the consensus of its reads' windows, and the allele sits at its OWN reads' junction (`own`: the
    representative read's, whose frame the consensus junction is in; round 18 (b)), not at the breakend, which is a
    cluster's mode a few bases from some of its alleles (2026-10-05)."""
    out = []
    for k, cl in allele_clusters(be, windows, ident_of, allele_identity):
        a = _allele(contig, be, cl, windows, ident_of, min_support, own, allele_identity)
        a.far = (be, k)                  # which far material: the pairing must not join two of one breakend (2a)
        out.append(a)
    return out


def allele_clusters(be: tuple, windows: dict, ident_of: dict, allele_identity: float = 0.98) -> list:
    """The read clusters `alleles_at` builds its alleles from (far side, near side, junction segment), as
    (k, reads) pairs: k = the index of the far-material cluster the reads came from (`Allele.far`)."""
    pos, side = be
    far = {n: (w[0][w[1]:] if side == "R" else w[0][:w[1]]) for n, w in windows.items()}
    far = {n: t for n, t in far.items() if len(t) >= REP_MIN}
    if not far:
        return []
    near_side = "L" if side == "R" else "R"          # the near side runs away from the junction the other way
    groups = []
    for k, cl in enumerate(cluster_tails(far, side, min_identity=allele_identity)):
        near = {n: (windows[n][0][:windows[n][1]] if side == "R" else windows[n][0][windows[n][1]:]) for n in cl}
        for g in cluster_tails(near, near_side, min_identity=allele_identity):
            groups += [(k, x) for x in _split_by_junction(g, windows, side, ident_of, allele_identity)]
    return groups


def _allele(contig: str, be: tuple, cl: list, windows: dict, ident_of: dict, min_support: int, own: Optional[dict],
            identity: float = 0.98, ref_index=None, window=None) -> Allele:
    """One allele from its reads: the consensus of their windows, at the representative read's own junction. With
    the reference (`ref_index`) the consensus is built over the allele's junction window (`haplotype.junction_window`,
    2026-10-08; `window` = one computed already, False = computed and none), without it over whole read halves."""
    wins = {n: windows[n] for n in cl}
    rep_read = junction_representative(wins)                               # haplotype._common_split's representative
    at = (own or {}).get(rep_read, be[0])
    if window is None and ref_index is not None:
        window = junction_window(wins, contig, ref_index, at, be[1], min_support=min_support,
                                 max_reads=MAX_CONSENSUS_READS, ident=ident_of, identity=identity)
    cons, jc = consensus_at(wins, min_support=min_support, max_reads=MAX_CONSENSUS_READS, ident=ident_of,
                            identity=identity, window=window or None)
    if confseq.active():
        # ont: the consensus is plain text, so every base of it would count as confident; a base is confident where at
        # least one member read carries it confidently (a one-read allele: that read's own mask), so the tails sliced
        # from it compare over the both-confident columns (`_tail_matches`)
        # the junction of a window and the junction of the consensus are one point: the anchor of each read's placement
        ms = sorted(wins, key=lambda n: -len(wins[n][0]))[:MAX_CONSENSUS_READS]
        cons = confseq.mask_from_reads(cons, [wins[n][0] for n in ms], anchors=[(wins[n][1], jc) for n in ms])
    vals = [ident_of[r] for r in cl if ident_of.get(r) is not None]
    ident = (round(median(vals), 4), round(min(vals), 4), round(max(vals), 4)) if vals else (None, None, None)
    return Allele(contig, at, be[1], list(cl), wins, cons, jc, ident)


def _split_by_junction(cl: list, windows: dict, side: str, ident_of: dict, fallback: float) -> list:
    """One allele is one molecule ACROSS the junction: a read joins when its junction segment (SAME_FLANK of its own
    host-side bases and REP_MIN beyond the junction, each cut to what the group's representative also holds:
    `haplotype.shared_segment`) lies inside the representative's window within the two reads' own error budget
    (`bridge.error_budget` at their alignment identity; edlib HW). cluster_tails anchors far and near sides separately
    with a 100 bp slack (a clip boundary a few bases off) at the allele bar, so two deletions 39 / 34 bp apart passed
    both; at the junction they differ by ~20 edits, which only the reads' own error budget
    (~5 at HiFi identity) separates (2026-10-05, test_jittered_placements). The far side's material is the allele
    bar's question (cluster_tails); here it enters with REP_MIN bases only. A read clipped a few bases off its
    junction carries the same molecule and fits exactly. Greedy; a group's representative (its first read) is the
    read holding the most bases of that segment (`haplotype.junction_representative`), never merely the longest
    window: prophage s3 857900's longest window held 408 host bases, every other read's 500 bp segment missed by
    ~95 edits and 24 reads of one molecule were split off (2026-10-06)."""
    import edlib
    identity = fallback
    if len(cl) < 2:
        return [cl]
    lf, rf = (SAME_FLANK, REP_MIN) if side == "R" else (REP_MIN, SAME_FLANK)
    order = sorted(cl, key=lambda n: junction_rank(n, windows[n], lf, rf))
    out: list = []
    for n in order:
        for g in out:
            seg = shared_segment(windows[n], windows[g[0]], lf, rf)[0].upper()
            rid = min(ident_of.get(n) or fallback, ident_of.get(g[0]) or fallback)
            k = int(error_budget(len(seg), rid, reads=2)) + 1
            if (edlib.align(seg, windows[g[0]][0].upper(), mode="HW", task="distance", k=k)["editDistance"] >= 0
                    and _far_sides_agree(windows[n], windows[g[0]], side, rid, identity)):
                g.append(n); break
        else:
            out.append([n])
    return out


def _begins_with(far: str, block: str, side: str, read_identity: float) -> bool:
    """The read's far side (R: from the junction on; L: up to it) begins at the junction with `block`, over as much of
    it as the far side holds (at least REP_MIN bases), within the two sequences' error budget."""
    import edlib
    n = min(len(far), len(block))
    if n < REP_MIN:
        return False
    q, t = (far[:n], block[:n]) if side == "R" else (far[-n:], block[-n:])
    k = int(error_budget(n, read_identity, reads=2)) + 1
    return edlib.align(q.upper(), t, mode="NW", task="distance", k=k)["editDistance"] >= 0


def _lands(events: list) -> bool:
    """A deletion's far side is host at another locus (a landing); an insertion's is material."""
    return any(e.type == "DEL" for e in (events or []))


def _far_side(w: tuple, side: str) -> str:
    return w[0][w[1]:] if side == "R" else w[0][:w[1]]


def _far_sides_agree(wa: tuple, wb: tuple, side: str, read_identity: float, identity: float) -> bool:
    """The two reads' far sides (beyond each one's junction) agree over their WHOLE shared length: prefix-anchored at
    the junction (edlib SHW, the longer side's excess free), within the allele bar plus the reads' own error budget.
    cluster_tails accepts tails agreeing over 90 % of the shorter one (an allowance for ragged clip ends), so an
    X-only carrier [X][reference] and a compound carrier [X][spacer][Y] that share 3,170 of 3,500 bases were one
    allele at one breakend and two at the other (M32's compound, 2026-10-05)."""
    import edlib
    fa_ = wa[0][wa[1]:] if side == "R" else wa[0][:wa[1]][::-1]
    fb_ = wb[0][wb[1]:] if side == "R" else wb[0][:wb[1]][::-1]
    if len(fa_) > len(fb_):
        fa_, fb_ = fb_, fa_
    if len(fa_) < REP_MIN:
        return True
    if confseq.active():
        # ont: the identity over the both-confident columns of the same SHW placement, at the allele bar: the budget
        # below reads the aligned part's identity (0.99+), which says nothing about two noisier far sides (DESIGN
        # "Nanopore R10.4.1: read against read over the both-confident columns")
        return confseq.stat_edlib(fa_.upper(), fb_.upper(), mode="SHW", k=confseq.edit_cap(len(fa_))).passes(identity)
    k = int((1 - identity) * len(fa_)) + int(error_budget(len(fa_), read_identity, reads=2)) + 1
    return edlib.align(fa_.upper(), fb_.upper(), mode="SHW", task="distance", k=k)["editDistance"] >= 0


def _same_junctions(pa, pb, tol: int = REP_MIN) -> bool:
    """Two event-less two-sided paths (a back-jump seen from its two breakends) are one molecule when both host
    junctions agree within junction noise."""
    return (pa.jr is not None and pb.jr is not None and pa.jl is not None and pb.jl is not None
            and abs(pa.jr - pb.jr) <= tol and abs(pa.jl - pb.jl) <= tol)


def _holds_breakend(path, be: tuple) -> bool:
    """The breakend (0-based junction index, side) is an INNER junction of the path: an R breakend p is the last
    base of a + strand piece of the contig that is not the path's last piece, an L breakend the first base (p + 1) of
    one that is not its first, within REP_MIN (junction noise)."""
    p, side = be
    pcs = path.pieces
    lo, hi = _own_span(path)
    for i, pc in enumerate(pcs):
        if pc.kind != "ref" or pc.contig != path.contig or pc.strand != 1:
            continue
        if side == "R" and lo <= i < hi and abs(pc.r_en - p) <= REP_MIN:
            return True
        if side == "L" and lo < i <= hi and abs(pc.r_st - (p + 1)) <= REP_MIN:
            return True
    return False


def _own_span(path) -> tuple:
    """The piece indices whose junctions are the path's own: all of them, or, for a path anchored at its own junction
    (`haplotype._anchor_at_junction`), its two anchors and what lies between (one-sided: its anchor and the tail) - a
    junction beyond them is another event's, whose reads the consensus merely ran on into (its own group describes
    it)."""
    b = getattr(path, "bounds", None)
    n = len(path.pieces) - 1
    if b is None:
        return 0, n
    if path.anchoring == "one_sided_R":
        return b[0], n
    if path.anchoring == "one_sided_L":
        return 0, b[1]
    return b


def _core(a: Allele, host: int = 500) -> str:
    """The part of a one-sided allele's consensus that is its own: the tail and `host` bases of the host side."""
    return a.cons[max(0, a.jc - host):] if a.side == "R" else a.cons[:a.jc + host]


def _core_within(a: Allele, path) -> Optional[str]:
    """The allele's consensus over the whole extent the path also holds on both sides of the allele's junction, which
    must be one of the path's own junctions (`_holds_breakend`); None otherwise or when the path holds less than
    REP_MIN of material beyond it. Two views of one molecule from its two ends overlap only partly (the reads at a
    foreign molecule's L exit carry 3.7 kb of its foreign side, the reads at its R exit 176 bp: near s3 737918), so
    the test is their agreement over what both hold - on the NEAR side too: host carriers of an insertion whose tail
    equals a foreign pile's continue into host where the foreign reads leave it (M38's shape,
    test_host_carriers_beside_a_foreign_pile_are_their_own_allele_and_stand)."""
    n = len(a.cons)
    lo, hi = _own_span(path)
    for i, pc in enumerate(path.pieces):
        if pc.kind != "ref" or pc.contig != path.contig or pc.strand != 1:
            continue
        if a.side == "R" and lo <= i < hi and abs(pc.r_en - a.pos) <= REP_MIN:
            far, near = len(path.seq) - pc.q_en, pc.q_en
        elif a.side == "L" and lo < i <= hi and abs(pc.r_st - (a.pos + 1)) <= REP_MIN:
            far, near = pc.q_st, len(path.seq) - pc.q_st
        else:
            continue
        if far < REP_MIN:
            return None
        if a.side == "R":
            return a.cons[a.jc - min(a.jc, near):a.jc + min(n - a.jc, far)]
        return a.cons[a.jc - min(a.jc, far):a.jc + min(n - a.jc, near)]
    return None


SAME_FLANK = 500           # host bases on each side of a compared haplotype (signals.py's junction_seq window)


def _event_pieces(ev, lo: int, hi: int) -> list:
    """The molecule an event claims over the reference window [lo, hi) (0-based), as pieces: ("r", a, b) reference
    bases, ("rc", a, b) their reverse complement, ("s", seq) material. 1-based closed event coordinates, INS after
    `start`, a tandem duplication of s..e reads [..e][s..]."""
    s, e = int(ev.start), int(ev.end)
    if ev.type == "DEL":
        return [("r", lo, s - 1), ("r", e, hi)]
    if ev.type == "INS":
        return [("r", lo, s), ("s", ev.alt or ""), ("r", s, hi)]
    if ev.type == "REP":
        return [("r", lo, s - 1), ("s", ev.alt or ""), ("r", e, hi)]
    if ev.type == "INV":
        return [("r", lo, s - 1), ("rc", s - 1, e), ("r", e, hi)]
    if ev.type == "DUP":
        return [("r", lo, e), ("r", s - 1, hi)]
    return []


def _piece_len(p) -> int:
    return len(p[1]) if p[0] == "s" else max(0, p[2] - p[1])


def _piece_seq(ref: str, p, a: int, b: int) -> str:
    """Bases a..b (0-based, half-open, within the piece) of one piece."""
    if p[0] == "s":
        return p[1][a:b]
    if p[0] == "r":
        return ref[p[1] + a:p[1] + b]
    n = p[2] - p[1]
    return revcomp(ref[p[1] + n - b:p[1] + n - a])


def _hap_ends(ref: str, pieces: list, n: int) -> tuple:
    """(first n, last n) bases of the molecule the pieces spell, without building the middle (an inversion or a
    duplication of a Mb segment is never materialised)."""
    head, need = [], n
    for p in pieces:
        if need <= 0:
            break
        k = min(need, _piece_len(p)); head.append(_piece_seq(ref, p, 0, k)); need -= k
    tail, need = [], n
    for p in reversed(pieces):
        if need <= 0:
            break
        L = _piece_len(p); k = min(need, L); tail.append(_piece_seq(ref, p, L - k, L)); need -= k
    return "".join(head), "".join(reversed(tail))


def _same_events(ea: list, eb: list, ref: Optional[str] = None, read_identity: Optional[float] = None, tol: int = REP_MIN,
                 identity: float = 0.98, reach: Optional[int] = None, by_reads: bool = False) -> bool:
    """Two described haplotypes claim the same events: the same number, each of the same type (a DEL, an INS and a REP
    are spellings, compared as molecules when `ref` is given), its placements within
    `reach` of each other (the reads' reach: the shorter haplotype's length; `tol` without one), and the same
    MOLECULE: each event's haplotype over common reference anchors (SAME_FLANK of host on
    each side) by global edit distance, the host bases within the reads' own error budget (`read_identity`: where a
    junction lies is the reads' evidence) and the material within the allele bar (`identity`). Two placements of one event inside a junction
    homology spell the identical molecule; two different deletions 39 bp apart differ by every base between them
    (2026-10-05, the same rule the inserts of two same-length elements needed: step A of commit 4). An inversion or a
    duplication is compared at its two ends (its segment is reference in both). The placements are not compared within a
    fixed tolerance: in an exact tandem array the aligner writes one deletion whole units apart (grid v3: 3.3 kb), the
    molecule is identical, and only the haplotype decides (2026-10-05). The reads' error budget is that of the host
    bases at the junctions (SAME_FLANK on each side), whatever the distance between the two placements: both
    haplotypes spell the bases between the placements with the same reference, so the reads' errors put no
    difference there, and a budget over the whole span grew with it until it held the events themselves (M211, HG002
    chr20: a 165 bp insertion and a 110 bp deletion 23.5 kb apart differ by 275 bases, the budget over 24.6 kb at read
    identity 0.9926 was 429, and the deletion's row was merged into the insertion's). Without `ref` the inserts alone are compared
    within `tol` (two 8 kb elements at one site are two alleles, whatever their sizes say). `by_reads`: the two
    haplotypes come from alleles alleles_at separated by their far material, so their material must agree within the
    reads' own error budget, not the allele bar (`_two_materials`; mins h_8k_8k_div2pct, 2026-10-07: two 8 kb alleles
    1.9 % apart, kept apart by every read pair, were merged here as consensuses and voted into a chimera)."""
    if len(ea) != len(eb) or not ea:
        return False
    import edlib
    for x, y in zip(ea, eb):
        far = tol if (ref is None or reach is None) else max(tol, reach)
        # a deletion, an insertion and a replacement are spellings: with the reference at hand the molecules decide
        # (near_s1 757997: one crossing read spelled the IS insertion a 5 bp REP, its read errors in the skipped
        # bases, and the 27-read INS of the same molecule stood beside it as another event)
        spellings = ref is not None and {x.type, y.type} <= {"DEL", "INS", "REP"}
        if (x.type != y.type and not spellings) or abs(x.start - y.start) > far or abs(x.end - y.end) > far:
            return False
        if ref is None:
            if x.alt or y.alt:
                n = max(len(x.alt), len(y.alt))
                k = (material_budget(n, read_identity, identity) if by_reads and read_identity
                     else int((1 - identity) * n)) + 2 * abs(x.start - y.start) + 2
                if abs(len(x.alt) - len(y.alt)) > k:
                    return False
                if edlib.align(x.alt.upper(), y.alt.upper(), mode="NW", task="distance", k=k)["editDistance"] < 0:
                    return False
            continue
        lo = max(0, min(x.start, y.start) - 1 - SAME_FLANK)
        hi = min(len(ref), max(x.end, y.end) + SAME_FLANK)
        px, py = _event_pieces(x, lo, hi), _event_pieces(y, lo, hi)
        lx, ly = sum(map(_piece_len, px)), sum(map(_piece_len, py))
        if x.type in ("INV", "DUP"):
            n = min(lx, ly, 4 * SAME_FLANK)
            pairs = list(zip(_hap_ends(ref, px, n), _hap_ends(ref, py, n)))
            noisy = n
        else:
            pairs = [(_hap_ends(ref, px, lx)[0], _hap_ends(ref, py, ly)[0])]
            noisy = 2 * SAME_FLANK                # the flanks: the bases between two placements carry no read error
        alt_len = max(len(e.alt or "") if e.type in ("INS", "REP") else 0 for e in (x, y))
        # material: within the allele bar, or, for two molecules alleles_at separated by their far material
        # (`by_reads`), within what sequencing error alone puts between two reads, never more than the bar
        # (`bridge.material_budget`, `_two_materials`)
        mat = (material_budget(alt_len, read_identity, identity) if by_reads and read_identity
               else int((1 - identity) * alt_len))
        for hx, hy in pairs:
            host = min(max(len(hx), len(hy)) - alt_len, noisy)
            k = int(error_budget(host, read_identity or identity, reads=2)) + mat + 1
            if abs(len(hx) - len(hy)) > k:
                return False
            if edlib.align(hx.upper(), hy.upper(), mode="NW", task="distance", k=k)["editDistance"] < 0:
                return False
    return True


def _split_by_far_material(fa_, fb_) -> bool:
    """Two alleles (or rows built from them) that alleles_at put in different far-material clusters of one breakend:
    `fa_` / `fb_` are sets of (breakend, cluster index)."""
    return any(x[0] == y[0] and x != y for x in fa_ for y in fb_)


def _two_materials(a: "Allele", b: "Allele", allele_identity: float) -> bool:
    """Do two alleles of one breakend carry two far materials? alleles_at answered it from the READS
    (`bridge.cluster_tails`, the allele bar applied to read pairs, whose own errors count against it); comparing the
    two CONSENSUS tails at the same allele bar is a second, laxer verdict, since a consensus carries no read errors:
    two variants 2 % apart pass it where every read pair across them fails (repeat arena A7, 2026-10-07: two 24 kb
    alleles of one site 2 % apart became one L pairing unit, both R alleles were paired with it, and the walks closed
    one allele or none). Alleles cluster_tails split are therefore two materials when their consensus tails differ
    by more than sequencing error alone puts between two reads (`bridge.error_budget` at their identity); a split
    within that noise (a 142 bp single-read tail the short-tail test cut off by one error) is one material. Alleles
    of different breakends, or of one far cluster split by their near side / junction (prophage_s1 21410), are not
    judged here."""
    if a.far is None or b.far is None or not _split_by_far_material({a.far}, {b.far}):
        return False
    n = min(len(a.tail), len(b.tail)) - abs(a.pos - b.pos)
    if n < REP_MIN:
        return False
    known = [x for x in (a.ident[0], b.ident[0]) if x is not None]
    rid = min(known) if known else allele_identity
    # the reads' noise, never laxer than the allele bar (`bridge.material_budget`): at read identity 0.985 two reads
    # differ by ~3 %, and taking that as the tolerance joined variants the bar itself separates
    noise = max(1.0 - (material_budget(n, rid, allele_identity) + 1) / n, allele_identity)
    return not _tail_matches(a.tail, b.tail, a.side, min_identity=noise, shift=a.pos - b.pos)


def _fits_inside(seq: str, hap: str, identity: float) -> bool:
    """`seq` lies inside `hap` within the reads' own error budget (two reads of one element)."""
    import edlib
    if not seq or not hap or len(seq) > len(hap):
        return False
    k = int(error_budget(len(seq), identity, reads=2)) + 1
    return edlib.align(seq.upper(), hap.upper(), mode="HW", k=k)["editDistance"] >= 0


# ------------------------------------------------------------------------------------------------ walks
class Walker:
    """The molecules of one contig: alleles per breakend group, their paths, the pairing of one-sided paths."""

    def __init__(self, contig: str, ref_index, ref_seq: str, edge_fn, fa, min_support: int, clip_tol: int,
                 pair_window: int, bridge_pair_window: int, allele_identity: float = 0.98, log=None, pool=None):
        self.contig, self.ref, self.cref, self.edge, self.fa = contig, ref_index, ref_seq, edge_fn, fa
        self.pool = pool                    # the read pool of M145's context test (resolve_one_sided; None = no reads)
        self.min_support, self.clip_tol, self.pair_window, self.bridge_window = min_support, clip_tol, pair_window, bridge_pair_window
        self.allele_identity = allele_identity
        self.rows: list = []
        self.breakends: dict = {}           # side -> sorted breakend positions of every group (molecules_from_junctions)
        self.one_sided: list = []           # unpaired Allele objects
        self.foreign: list = []             # (breakend, Allele) anchored in host at neither end, judged after every group
        self.ident_of: dict = {}            # read -> signals.py's alignment identity (molecules_from_junctions)
        self.log = log or (lambda m: None)
        self.prof_parent: Optional[dict] = None   # --profile: the walls of resolve_one_sided's parts

    def ref_fetch(self, contig, a, b):
        return self.cref[max(a, 0):b]

    def walk(self, a: Allele, expect_r=None, expect_l=None):
        lo = min(a.pos, expect_r or a.pos, expect_l or a.pos)
        hi = max(a.pos, expect_r or a.pos, expect_l or a.pos)
        return self._in_place(describe(a.cons, self.contig, self.ref, hint_lo=lo + 1, hint_hi=hi + 1, expect_r=expect_r,
                                       expect_l=expect_l, jc=a.jc, side=a.side))

    def _host_departs(self, s: int, e: int, edge: str) -> bool:
        """The host has a junction of its own at the outer edge of the block [s, e]: a breakend group where the host
        leaves before s (an R breakend at s - 1, up to the target-site band after it) or returns after e (an L
        breakend whose return is e + 1, up to the band before it) - cis_views' left_edge / right_edge band, read off
        the contig's breakend groups (every clip of >= min_clip bp is one). A breakend within junction noise of the
        block's other edge is that edge's own, not this one's."""
        import bisect
        tol = self.clip_tol
        if edge == "left":
            lo, hi, other, pool = s - 1 - REP_MIN, s - 1 + tol, e, self.breakends.get("R", [])
        else:
            lo, hi, other, pool = e - tol, e + REP_MIN, s - 1, self.breakends.get("L", [])     # L breakend = return - 1
        i = bisect.bisect_left(pool, lo)
        return any(q <= hi and abs(q - other) > REP_MIN for q in pool[i:i + 16])

    def _in_place(self, path):
        """A host block is the molecule's host IN PLACE only where the reads show it so (M95). A two-sided path
        [M][block s..e][..host C..] whose outermost host block is bounded on its outer side by material M (the reads
        reach past the block's edge and continue into a repeat copy / novel bases / a block placed elsewhere, never
        into the host beside it) has two readings: the block in place with M a second event of the molecule inserted
        at the block's edge (then the host itself has a junction there: the reads of M's insertion leave the host at
        s - 1 into M, its other junction), or [M][block] the material of ONE insertion at C, the block a host-derived
        copy (M72's reading). The first needs that junction; without it no read anchors M in host beside the block
        and the deletion-shaped junction is the insertion's own: the path is the one-sided view of C with [M][block]
        as its tail. hostblock_s1 927872 ([novel 800][IS copy][97502-99038] inserted at 927872): the reads at
        99038|927873 all begin in the IS copy or inside the block, no read leaves the host at 97501 (0 clips; every
        true deletion of the stress sets with material beyond its block has 2-33 there), and the path was written
        DEL 99039-927872 (828 kb). A path bounded on both sides is left to cis_views (a molecule host at neither end
        beyond its blocks)."""
        from .haplotype import _is_host
        if path.anchoring != "two_sided" or path.jr is None or path.jl is None:
            return path
        pcs = path.pieces
        host = [i for i, p in enumerate(pcs) if _is_host(p, self.contig)]
        if len(host) < 2:
            return path
        mat = lambda rng: sum(pcs[i].qlen for i in rng)
        b0, b1 = pcs[host[0]], pcs[host[-1]]
        lb = mat(range(0, host[0])) > REP_MIN and not self._host_departs(b0.r_st, b0.r_en, "left")
        rb = mat(range(host[-1] + 1, len(pcs))) > REP_MIN and not self._host_departs(b1.r_st, b1.r_en, "right")
        if lb == rb:
            return path

        def kind(p) -> str:
            if p.kind == "novel":
                return "novel"
            if p.divergent:
                return "divergent"
            return "elsewhere" if p.placed else "repeat"
        # the outer end's kind, past a sub-floor novel stub (classify_ends' rule)
        outer = lambda k, step: pcs[k + step] if pcs[k].kind == "novel" and pcs[k].qlen <= REP_MIN and len(pcs) > 1 else pcs[k]
        if lb:
            return replace(path, anchoring="one_sided_L", left=kind(outer(0, 1)), jr=None, jr_q=None, far_anchor=None,
                           bounds=None, material_block=(b0.r_st, b0.r_en))
        return replace(path, anchoring="one_sided_R", right=kind(outer(len(pcs) - 1, -1)), jl=None, jl_q=None, far_anchor=None,
                       bounds=None, material_block=(b1.r_st, b1.r_en))

    # ---- one breakend group
    def group(self, g: Group, windows: dict, ident_of: dict, own: Optional[dict] = None,
              placed: Optional[dict] = None) -> None:
        """`placed`: {breakend: the reads whose alignment there the aligner placed (MAPQ >= 20)}, None = all of them
        (`_placed_here`: an allele none of whose reads is placed at its breakend is no allele there)."""
        t0 = _pt()
        clusters = {be: allele_clusters(be, windows.get(be, {}), ident_of, self.allele_identity) for be in g.breakends}
        if placed is not None:
            for be, cls in clusters.items():
                kept = [(k, cl) for k, cl in cls if _placed_here(cl, placed.get(be, set()))]
                if len(kept) < len(cls):
                    gone = sum(len(cl) for k, cl in cls) - sum(len(cl) for k, cl in kept)
                    self.log(f"{self.contig}:{be[0]}{be[1]}: {len(cls) - len(kept)} allele(s) of {gone} read(s) none of "
                             f"whose alignments the aligner placed here (MAPQ < 20): no allele at this breakend")
                clusters[be] = kept
        _prof_add("allele_clusters", t0)
        # every allele's consensus MSAs side by side when the run has free CPU slots (haplotype.prefetch_consensus:
        # the memo the _allele calls below read; the values are theirs)
        # the junction window of every allele (haplotype.junction_window: its extent reads described once), so the
        # prefetched MSAs are the ones _allele runs
        sets = [(be, k, cl, {n: windows[be][n] for n in cl}) for be, cls in clusters.items() for k, cl in cls]
        t0 = _pt()
        jw = [junction_window(w, self.contig, self.ref,
                              ((own or {}).get(be) or {}).get(junction_representative(w), be[0]), be[1],
                              min_support=self.min_support, max_reads=MAX_CONSENSUS_READS, ident=ident_of,
                              identity=self.allele_identity) if len(w) >= 2 else None for be, _, _, w in sets]
        _prof_add("junction_window", t0)
        t0 = _pt()
        prefetch_consensus([w for _, _, _, w in sets], min_support=self.min_support, max_reads=MAX_CONSENSUS_READS,
                           ident=ident_of, identity=self.allele_identity, windows=jw)
        by_be: dict = {be: [] for be in clusters}
        for (be, k, cl, _), win in zip(sets, jw):
            a = _allele(self.contig, be, cl, windows.get(be, {}), ident_of, self.min_support, (own or {}).get(be),
                        self.allele_identity, ref_index=self.ref, window=win or False)
            a.far = (be, k)              # which far material: the pairing must not join two of one breakend (2a)
            by_be[be].append(a)
        _prof_add("consensus", t0)
        r_bes = [be for be in g.breakends if be[1] == "R"]
        l_bes = [be for be in g.breakends if be[1] == "L"]
        exp_r = r_bes[0][0] if len(r_bes) == 1 else None
        exp_l = l_bes[0][0] + 1 if len(l_bes) == 1 else None
        alleles = []
        t0 = _pt()
        for be, al in by_be.items():
            for a in al:
                alleles += [(be, x) for x in self._split_landing(a, be, exp_r, exp_l, ident_of, own)
                            if placed is None or _placed_here(x.reads, placed.get(be, set()))]
        _prof_add("split_landing", t0)
        if _PROF is not None:
            _PROF["n_alleles"] = len(alleles)
            _PROF["n_alleles_1read"] = sum(1 for _, a in alleles if len(a.reads) < 2)
        t0 = _pt()
        for be, a in alleles:
            # a read at this breakend proves this breakend; the other expectation is a hint only when the group has
            # exactly one breakend of that side
            a.path = self.walk(a, expect_r=exp_r if be[1] == "R" or exp_r is not None else None,
                               expect_l=exp_l if be[1] == "L" or exp_l is not None else None)
            if a.path.anchoring == "two_sided" and a.path.jr is not None and a.path.jl is not None:
                a.events = events_from_path(a.path, self.ref_fetch)
                continue
            # a one-sided view of a two-breakend junction: describe again with this breakend alone
            a.path = self.walk(a, expect_r=be[0] if be[1] == "R" else None, expect_l=be[0] + 1 if be[1] == "L" else None)
            if a.path.anchoring != "two_sided":
                # the breakend may lie INSIDE the molecule's material: [flank][IS copy][flank] reads placed on the IS
                # copy prove the copy's edge, while their host anchors are where the IS was inserted (4_C, round 14's
                # "far clip returns to the near flank"). Described without expectations, such a read is two-sided;
                # it is this breakend's molecule only when the breakend is one of the path's own junctions.
                inner = self.walk(a)
                if inner.anchoring == "two_sided" and (_holds_breakend(inner, be) or self._claims_cluster(inner, g, a)):
                    a.path = inner
                elif self._at_other_group(inner, g):
                    # the reads' own junction is another group's breakend: their molecule is that group's to
                    # describe. A read is fetched at every breakend whose junction lies within the target-site band
                    # (CLIP_TOL) of its own, and described against THIS breakend a host end fails the expectation:
                    # near s1 501150 L fetched the L reads of the 12 kb insertion at 501506 and, its host end 356 bp
                    # off the expected junction, called the insertion's molecule FOREIGN; near s2 202623 R (a TSD
                    # pair) fetched the carriers of the deletion 202402-203431 and wrote them a one-sided row beside
                    # the deletion; near s1 757997 L, the insertion 345 bp away's IS reads
                    a.used = True
                    continue
            if a.path.anchoring == "two_sided":
                a.events = events_from_path(a.path, self.ref_fetch)
            else:
                self.crossing_read(a)
            mb = getattr(a.path, "material_block", None)
            if mb is not None and a.path.anchoring in ("one_sided_R", "one_sided_L"):
                # the block was read as material (_in_place): the molecule's junction is its host anchor's, so an
                # allele of the block's own edge is the one-sided allele of that anchor (its tail [M][block])
                side = "R" if a.path.anchoring == "one_sided_R" else "L"
                a.pos, a.side = (a.path.jr, "R") if side == "R" else (a.path.jl - 1, "L")
                a.jc = a.path.jr_q if side == "R" else a.path.jl_q
                a.note = ((a.note + "; ") if a.note else "") + (
                    f"the host block {mb[0]}-{mb[1]} is bounded on its outer side by material and the host has no "
                    f"junction there: inserted material, not host in place (M95)")
        _prof_add("walk", t0)
        t0 = _pt()
        # two-sided paths, the best supported first; a two-sided allele of another breakend describing the same
        # events (one junction seen from its breakends) joins it, and so does a one-sided allele whose reads are
        # mostly this walk's reads or whose junction core (its tail and 500 bp of host) lies inside the path (what
        # the absorb passes did by position)
        done = set()
        two = [a for _, a in alleles if a.path.anchoring == "two_sided"]
        two.sort(key=lambda a: (-len(a.reads), -len(a.path.seq)))
        for a in two:
            if id(a) in done:
                continue
            done.add(id(a))
            members = list(a.reads)
            mw: dict = {}
            _add_windows(mw, a)
            fars = {a.far} - {None}
            for _, b in alleles:
                if id(b) in done or b is a or b.used:
                    continue
                if b.path.anchoring == "two_sided":
                    if (_same_events(a.events, b.events, self.cref, _min_ident(a.ident, b.ident), identity=self.allele_identity,
                                     reach=min(len(a.path.seq), len(b.path.seq)),
                                     by_reads=_split_by_far_material(fars, {b.far} - {None}))
                            or (not a.events and not b.events and _same_junctions(a.path, b.path))):
                        done.add(id(b)); members += b.reads; _add_windows(mw, b); fars |= {b.far} - {None}
                elif ((2 * len(set(b.reads) & set(members)) >= len(b.reads)
                       or (_fits_inside(_core(b), a.path.seq, b.ident[0] or 0.99)
                           # a tail wholly inside a repeat copy fits every molecule whose far HOST reaches a copy: no
                           # evidence for a landing (inserted material is another matter: the tails are its reads)
                           and not (_lands(a.events) and self.ref.seq_is_repeat(b.tail, self.contig))))
                      # a path anchored at its own junction holds only the junctions within its anchors: a junction
                      # its consensus ran on into is another event's (hostblock_s1: the H7 insertion's R junction at
                      # 666135 beyond the deletion 648029-664804, 34 + 5 reads that were joined to the deletion)
                      and (a.path.bounds is None or _holds_breakend(a.path, (b.pos, b.side)))):
                    done.add(id(b)); members += b.reads; _add_windows(mw, b); fars |= {b.far} - {None}
            members = list(dict.fromkeys(members))
            self.emit(a.path, members, ident=_ident_of(members, ident_of, a.ident), by=a.by, events=a.events, extra_status=a.note,
                      windows=mw, fars=fars)
        for be, a in alleles:
            if id(a) in done or a.used:
                continue
            if a.path.anchoring == "foreign":
                done.add(id(a))
                self.foreign.append((be, a))
            else:
                self.one_sided.append(a)
        _prof_add("rows", t0)

    def crossing_read(self, a: Allele) -> bool:
        """A read of a one-sided allele that crossed the whole insertion (its own window re-enters the host) closes
        it when most of the allele's other tails fit that read's insert (M21: an overlap inside a repeat copy is no
        closure, a read anchored in the unique flank on both sides is)."""
        for n in sorted(a.reads, key=lambda n: -len(a.windows[n][0]))[:CROSSING_TRIES]:
            w, j = a.windows[n]
            _prof_inc("n_crossing_describe")
            p = describe(w, self.contig, self.ref, hint_lo=a.pos + 1, hint_hi=a.pos + 1,
                         expect_r=a.pos if a.side == "R" else None, expect_l=a.pos + 1 if a.side == "L" else None,
                         jc=j, side=a.side)
            if p.anchoring != "two_sided" or p.jr is None or p.jl is None:
                continue
            ins = w[p.jr_q:p.jl_q] if p.jr_q is not None and p.jl_q is not None and p.jl_q > p.jr_q else ""   # between the host anchors
            tails = {m: (a.windows[m][0][a.windows[m][1]:] if a.side == "R" else a.windows[m][0][:a.windows[m][1]])
                     for m in a.reads if m != n}
            fit = [m for m, t in tails.items() if _tail_matches(t, ins, a.side, min_identity=self.allele_identity)] if ins else []
            if tails and 2 * len(fit) < len(tails):
                continue
            a.path, a.events, a.by = p, events_from_path(p, self.ref_fetch), "crossing_read"
            a.note = f"closed by a crossing read ({n}; {len(fit)}/{len(tails)} tails fit its insert)"
            return True
        return False

    def emit(self, path, reads: list, ident: tuple, by: str, extra_status: str = "", support_r=None, support_l=None,
             events=None, windows: Optional[dict] = None, fars=None) -> list:
        """The rows of one described molecule. `windows` = {read: [(sequence, junction index)]} of `reads`: each event
        of a two-sided path takes the reads that cross ITS junctions on the haplotype (`haplotype.event_reads`), with
        their own support_l / support_r and identity statistics; a one-sided path's row takes the reads that cross its
        host junction (`haplotype.junction_reads`, the same crossing test) and is not written with fewer than
        min_support of them. One rule for both: a junction is supported only by reads that cross it on the haplotype.
        Until 2026-10-08 a one-sided row took every read of its molecule: fp d100_none 1000382, a consensus no read
        carries (two reference reads cut 11 array units apart) described a one-sided junction that neither read
        crosses, and it became a PASS BND with support 2."""
        if events is None:
            events = events_from_path(path, self.ref_fetch) if path.anchoring == "two_sided" else []
        if path.anchoring == "two_sided" and not events:
            back = self._back_jump(path)
            if back is None:
                # the reference itself (a clip cluster of reads that continue the reference, or a circular contig's
                # end-to-start), or a departure below the SV floor: no record
                return []
            # a back-jump with no copy of the jumped block in the molecule: the junction is proven, the duplication
            # is not (shuai's conservative rule, 94_C 894280: no DUP unless a read comes through the whole unit). Until
            # 2026-10-05 this returned [] as "the reference itself" and the junction was lost; it is its two
            # breakends, each naming the other as its far anchor.
            rows = []
            for view in back:
                rows += self.emit(view, reads, ident, by, extra_status=(extra_status + "; " if extra_status else "")
                                  + "back-jump junction: no read through the jumped block (DUP unproven)",
                                  support_r=support_r, support_l=support_l, windows=windows)
            return rows
        mol_reads = list(reads)
        if path.anchoring in ("one_sided_R", "one_sided_L") and windows is not None:
            own = junction_reads(path, mol_reads, windows)
            if len(own) < self.min_support:
                j = path.jr if path.anchoring == "one_sided_R" else path.jl
                self.log(f"{self.contig}: one-sided junction {j} on the molecule {path.to_string()}: {len(own)} of its "
                         f"{len(mol_reads)} reads cross it (below min support): no row")
                return []
            if len(own) < len(mol_reads):
                reads, ident = own, _ident_of(own, self.ident_of, ident)
        left = support_r if support_r is not None else (len(reads) if path.anchoring in ("two_sided", "one_sided_R") else 0)
        right = support_l if support_l is not None else (len(reads) if path.anchoring in ("two_sided", "one_sided_L") else 0)
        walk_id = f"{self.contig}:{path.jr}-{path.jl}:{by}"
        per_event = (self._per_event(path, events, reads, windows, ident)
                     if path.anchoring == "two_sided" and events and windows is not None else None)
        raw = events
        if per_event is not None:
            events = _voted_events(path, events, per_event, windows, self.ref_fetch)
        rows = rows_from_path(path, events, reads, left, right, ident=ident, edge=0, by=by, fa=self.fa, walk_id=walk_id,
                              max_read_names=MAX_READ_NAMES, per_event=per_event)
        for k, r in enumerate(rows):
            r["edge"] = self.edge(self.contig, int(r["start"]), int(r["end"]),
                                  (int(r["end"]) - int(r["start"]) + 1) if r["type"] == "DEL" else 0)
            r["_events"] = events
            r["_reach"] = len(path.seq)
            r["_mol_reads"] = mol_reads                       # the molecule's reads (absorb_views' "mostly this walk's reads")
            r["_reads"] = list(reads)                         # the row's own reads
            if per_event is not None and k < len(per_event):
                r["_reads"], r["_left"], r["_right"] = per_event[k]["reads"], per_event[k]["left"], per_event[k]["right"]
            r["_path"] = path
            r["_far"] = set(fars or ())                      # the far-material clusters the molecule's alleles came from
        if path.anchoring == "two_sided" and len(rows) == len(events):
            for r, ev, ev0 in zip(rows, events, raw):
                r["_event"] = ev
                if windows is not None:                            # absorb_views / merge_same_event_rows vote again
                    r["_raw_event"], r["_by"] = ev0, by
                    r["_windows"] = {n: windows[n] for n in r["_reads"] if n in windows}
            if extra_status:
                r["status"] = (r["status"] + "; " if r["status"] else "") + extra_status
        self.rows.extend(rows)
        return rows

    def _per_event(self, path, events: list, reads: list, windows: dict, ident: tuple) -> list:
        """Each event's own reads (`haplotype.event_reads`: the reads crossing one of its junctions on the haplotype)
        with their counts per junction and their identity statistics (signals.py's per-read identity; unknown when none
        of them has one)."""
        out = []
        for ev, (own, left, right) in zip(events, event_reads(path, events, reads, windows)):
            out.append(dict(reads=own, left=left, right=right, support_l=len(left), support_r=len(right),
                            ident=_ident_of(own, self.ident_of, (None, None, None))))
            if len(own) < self.min_support <= len(reads):
                self.log(f"{self.contig}: {ev.type} {ev.start}-{ev.end} on the molecule {path.to_string()}: {len(own)} of its "
                         f"{len(reads)} reads cross its junctions (below min support)")
        return out

    def _split_landing(self, a: Allele, be: tuple, exp_r, exp_l, ident_of: dict, own: Optional[dict]) -> list:
        """An allele whose reads' far sides partly lie wholly inside a repeat copy of the contig and partly reach
        unique sequence: when the unique-reaching reads describe a LANDING (a deletion: the far side beyond this
        breakend is host at another locus), the repeat-only reads are their own allele - they agree with every
        molecule whose far host reaches a copy of the repeat, so they prove no landing (round 12 / 13: a block inside
        a repeat copy anchors nothing; round 19: "a read leaves its pair only on a unique landing"). 2678_C 983971:
        an element's L clips (its end) are a prefix of a split read's far side that ends in another copy of the
        element, and the four reads wrote a 60 kb deletion (2026-10-05). Inserted material is no landing: tails that
        are prefixes of an insert are its reads, and the allele stays whole."""
        if len(a.reads) < 2:
            return [a]
        rep_only = [n for n in a.reads if self.ref.seq_is_repeat(_far_side(a.windows[n], a.side), self.contig)]
        if not 0 < len(rep_only) < len(a.reads):
            return [a]
        u = _allele(self.contig, be, [n for n in a.reads if n not in rep_only], a.windows, ident_of, self.min_support,
                    (own or {}).get(be), ref_index=self.ref)
        p = self.walk(u, expect_r=exp_r if be[1] == "R" or exp_r is not None else None,
                      expect_l=exp_l if be[1] == "L" or exp_l is not None else None)
        # the landing is THIS junction's event: a deletion elsewhere on the molecule (a compound event the path holds:
        # hostblock_s2 77131, an IS insertion whose carriers' consensus runs back across the deletion 70304-73303) says
        # nothing about this junction's far side
        at_be = [e for e in (events_from_path(p, self.ref_fetch) if p.anchoring == "two_sided" else [])
                 if abs((e.q_st if be[1] == "R" else e.q_en) - u.jc) <= REP_MIN]     # on the haplotype: no placement slide
        if not _lands(at_be):
            return [a]
        # a read whose far side begins with the landing block lands uniquely when the part of the block it holds is
        # unique, whatever repeat copy follows it: near_s1 962340, a deletion whose return is an 84 bp unique spacer
        # before an IS copy inserted at 963873; four reads ending inside that copy hold the whole spacer, and
        # `seq_is_repeat` (a block covering 90 % of the query) called their far sides repeat-only. A landing block
        # that begins with a copy of the element (2678_C 983971) is proved by none of the element's reads.
        e = next(x for x in at_be if x.type == "DEL")
        from .haplotype import _is_host
        blk = next((pc for pc in p.pieces if _is_host(pc, self.contig)
                    and (pc.q_st == e.q_en if be[1] == "R" else pc.q_en == e.q_st)), None)
        if blk is not None:
            bseq = p.seq[blk.q_st:blk.q_en].upper()

            def lands_uniquely(n: str) -> bool:
                far = _far_side(a.windows[n], a.side)
                k = min(len(far), len(bseq))
                held = bseq[:k] if a.side == "R" else bseq[len(bseq) - k:]
                return (_begins_with(far, bseq, a.side, ident_of.get(n) or self.allele_identity)
                        and not self.ref.seq_is_repeat(held, self.contig))
            rep_only = [n for n in rep_only if not lands_uniquely(n)]
            if not rep_only:
                return [a]
            u = _allele(self.contig, be, [n for n in a.reads if n not in rep_only], a.windows, ident_of, self.min_support,
                        (own or {}).get(be), ref_index=self.ref)
        r = _allele(self.contig, be, rep_only, a.windows, ident_of, self.min_support, (own or {}).get(be),
                    ref_index=self.ref)
        u.far = r.far = a.far
        _prof_inc("n_split_landing")
        return [u, r]

    def _at_other_group(self, path, g: Group) -> bool:
        """The path's host junctions (jr / jl, described without expectations) include none of this group's breakends
        and at least one breakend of ANOTHER group of the contig (same side, within REP_MIN)."""
        js = []
        if path.jr is not None:
            js.append((path.jr, "R"))
        if path.jl is not None:
            js.append((path.jl - 1, "L"))
        if not js:
            return False
        mine = set(g.breakends)
        near = lambda p, s, pool: any(abs(p - q) <= REP_MIN for q, t in pool if t == s)
        if any(near(p, s, mine) for p, s in js):
            return False
        import bisect
        for p, s in js:
            lst = self.breakends.get(s, [])
            i = bisect.bisect_left(lst, p - REP_MIN)
            if any(abs(q - p) <= REP_MIN and (q, s) not in mine for q in lst[i:i + 8]):
                return True
        return False

    def _claims_cluster(self, path, g: Group, a: Allele) -> bool:
        """The path's events are the same MOLECULE as a deletion junction cluster of the group claims: inside an exact
        tandem array the aligner writes one deletion whole units away from where the clusterer placed it, and a whole
        read described against the group's breakends is then one-sided, its core (tail + host) never leaving the
        array (5 units missing and 10 fit the same core: 2026-10-05). Same molecule = identical haplotype within the
        reads' reach (_same_events)."""
        from .haplotype import Event
        evs = events_from_path(path, self.ref_fetch)
        if len(evs) != 1 or evs[0].type != "DEL":
            return False
        for j in g.junctions:
            if j.kind not in (CIGAR_DEL, SPLIT_DEL):
                continue
            claim = Event("DEL", j.seg[0], j.seg[1])
            if _same_events([claim], evs, self.cref, a.ident[0], identity=self.allele_identity, reach=len(path.seq)):
                return True
        return False

    def _back_jump(self, path):
        """A two-sided path without events whose second host anchor starts at least REP_MIN bases BEFORE the first
        one ends (and is not a circular contig's end-to-start): its two one-sided views, else None."""
        import dataclasses
        if path.jr is None or path.jl is None or path.jr - path.jl + 1 < REP_MIN:
            return None
        clen = len(self.cref) if self.cref else None
        if clen is not None and path.jl <= 1 + REP_MIN and path.jr >= clen - REP_MIN:
            return None
        hosts = [p for p in path.pieces if p.kind == "ref" and p.contig == self.contig and p.strand == 1]
        if path.bounds is not None:                     # anchored at its own junction: the blocks beside it
            hosts = [path.pieces[path.bounds[0]], path.pieces[path.bounds[1]]]
        if len(hosts) < 2:
            return None
        first, last = hosts[0], hosts[-1]
        fa_ = lambda pc: (pc.contig, pc.r_st, pc.r_en, "+")
        return [dataclasses.replace(path, anchoring="one_sided_R", jl=None, far_anchor=fa_(last)),
                dataclasses.replace(path, anchoring="one_sided_L", jr=None, far_anchor=fa_(first))]

    # ---- one-sided alleles: sequence pairing, distance pairing, one-sided rows
    def absorb_views(self) -> None:
        """A one-sided allele that is a VIEW of a molecule another breakend group described joins that molecule's
        rows: the molecule's path holds the allele's junction as one of its own (`_holds_breakend`) and the allele's
        core (its tail and 500 bp of host) lies inside the path - the rule group() applies to the alleles of one group,
        applied across groups, two-sided and foreign molecules alike. A read is fetched at every breakend whose junction
        lies within the target-site band (CLIP_TOL) of its own, so an allele can sit in a group that does not hold its
        molecule: near s1 757653, three L reads of the IS insertion at 757652 fetched by the insertion 345 bp away, a
        one-sided row beside the insertion they carry; near s2 203432, the carriers of the deletion 202402-203431 fetched
        by a TSD pair's R breakend 222 bp off; near s3 737918, a foreign molecule's reads at its L exit, whose
        consensus never reaches its R exit, while the reads at the R exit describe it whole (FOREIGN)."""
        mols = {}
        for r in self.rows:
            p = r.get("_path")
            if p is not None and p.anchoring in ("two_sided", "foreign"):
                mols.setdefault(id(p), (p, []))[1].append(r)
        for a in self.one_sided:
            if a.used or a.side not in ("R", "L") or not a.cons:
                continue
            hit = None
            for p, rows in sorted(mols.values(), key=lambda m: -len(m[1][0].get("_mol_reads") or [])):
                core = _core_within(a, p)
                if core is None:
                    continue
                shared = set(a.reads) & set(rows[0].get("_mol_reads") or [])
                if not (2 * len(shared) >= len(a.reads) or _fits_inside(core, p.seq, a.ident[0] or 0.99)):
                    continue
                # a tail wholly inside a repeat copy fits every molecule whose far host reaches a copy (group()'s rule)
                if _lands(rows[0].get("_events")) and self.ref.seq_is_repeat(a.tail, self.contig):
                    continue
                hit = rows
                break
            if hit is None:
                continue
            a.used = True
            # the view's reads join the molecule; each event row takes those crossing its own junctions (emit's rule)
            evs = [r.get("_event") for r in hit]
            att = (event_reads(p, evs, list(a.reads), _windows_of(a))
                   if p.anchoring == "two_sided" and all(e is not None for e in evs) else None)
            for k, r in enumerate(hit):
                old = list(r.get("_reads") or [])
                reads = list(dict.fromkeys(old + (list(a.reads) if att is None else att[k][0])))
                r["_reads"] = reads
                r["_mol_reads"] = list(dict.fromkeys(list(r.get("_mol_reads") or old) + list(a.reads)))
                r["reads"], r["support"] = ",".join(reads[:MAX_READ_NAMES]), len(reads)
                if r["type"] == "FOREIGN":
                    continue
                if att is None:
                    side = "support_r" if a.side == "L" else "support_l"
                    r[side] = int(r.get(side) or 0) + len(reads) - len(old)
                    continue
                r["_left"] = list(dict.fromkeys(list(r.get("_left") or []) + att[k][1]))
                r["_right"] = list(dict.fromkeys(list(r.get("_right") or []) + att[k][2]))
                r["support_l"], r["support_r"] = len(r["_left"]), len(r["_right"])
                r["id_median"], r["id_min"], r["id_max"] = _ident_of(reads, self.ident_of, (None, None, None))
                if len(reads) > len(old):                  # the view's reads vote on the event's material too
                    _revote_row(r, reads, {**_windows_of(a), **(r.get("_windows") or {})}, self.fa, self.ref_fetch)
            self.log(f"{self.contig}:{a.pos}{a.side}: {len(a.reads)} read(s) are a view of the molecule "
                     f"{hit[0]['type']} {hit[0]['start']}-{hit[0]['end']} described at another breakend: joined")

    def cis_views(self) -> None:
        """A molecule anchored in host at neither end whose host block at this breakend is bounded by two HOST
        junctions is no foreign genome: it is two events of one molecule within a read's reach, and at this breakend
        it is the one-sided view of its own event. [prophage end][host 857901-861112][IS start] (prophage s3: the
        18 kb prophage at 857900 and a 1.4 kb IS at 861111 in the same cells) was a FOREIGN row holding every L
        carrier of the prophage, which then had one side only and never closed; the same at prophage s2 925251 /
        927935, circle s2 1170744 / 1172618, near s2 649258 / 649504, near s3 991857 / 992213, cpr s3 560814 /
        566680. A junction is a host junction when a molecule anchored in host OUTSIDE the block departs there (the
        block's left edge: a host anchor ending before it, its right edge: one starting after it), within the
        target-site band of the edge; a foreign genome sharing a stretch of host leaves no host molecule departing
        where its shared stretch ends (near set's shared flanks, M38 / M59), so it stays FOREIGN. The view is the
        consensus cut at the block's far edge, described against that edge. The reads are fetched at every breakend
        within the target-site band (CLIP_TOL) of their own junction (read_windows), so the molecule is described at
        the band's neighbouring breakends too (near s2: at the 20 kb insertion's R breakend 246 bp before the block's
        right edge): each description is the view of the edge on its side, and the views of one molecule fold into
        one. The molecule's other carriers at the edge (cells without the second event, their windows ending in the
        block) are the same view: they agree over what both hold (`_core_within`, absorb_views' test; the block may
        be shorter than a flank)."""
        from .haplotype import _is_host
        anchored = [r["_path"] for r in self.rows if r.get("_path") is not None and r["_path"].anchoring == "two_sided"]
        anchored += [a.path for a in self.one_sided if a.path is not None and a.path.anchoring in ("one_sided_R", "one_sided_L")]
        tol = self.clip_tol

        # a target-site duplication puts the L junction up to CLIP_TOL BEFORE the R junction (haplotype.CLIP_TOL): the
        # block's left edge s is the L return, so the host departure jr lies at s - 1 or up to tol after it; the
        # right edge e is the R departure, so the L return jl lies at e + 1 or up to tol before it; REP_MIN the other
        # way. A junction within junction noise of the OTHER edge is that edge's own (a carrier of one of the events
        # alone departs at the right edge / returns at the left edge with its host running through the block), not
        # this edge's, however short the block.
        # And the host molecule must leave INTO material at the left edge (come back FROM material at the right
        # one): a deletion's junction lands in host, it is no junction of a molecule carrying material on that side
        # (near s3 437738-439137: a foreign genome carrying [IS_1030 copy + flank] whose block begins where the IS
        # is deleted in cell 8; the deletion's return 438769 lies within the band of the block's right edge 439137).
        def into_material(q) -> bool:
            k = next((i for i, x in enumerate(q.pieces) if x.q_st >= q.jr_q), None) if q.jr_q is not None else None
            return k is not None and not _is_host(q.pieces[k], self.contig)

        def from_material(q) -> bool:
            k = next((i for i in range(len(q.pieces) - 1, -1, -1) if q.pieces[i].q_en <= q.jl_q), None) if q.jl_q is not None else None
            return k is not None and not _is_host(q.pieces[k], self.contig)

        def left_edge(s: int, e: int) -> bool:  # host ends at s - 1 outside the block
            return any((q.jr is not None and s - 1 - REP_MIN <= q.jr <= s - 1 + tol and abs(q.jr - e) > REP_MIN
                        and q.anchoring in ("one_sided_R", "two_sided") and into_material(q)) for q in anchored)

        def right_edge(s: int, e: int) -> bool:  # host resumes at e + 1 outside the block
            return any((q.jl is not None and e + 1 - tol <= q.jl <= e + 1 + REP_MIN and abs(q.jl - s) > REP_MIN
                        and q.anchoring in ("one_sided_L", "two_sided") and from_material(q)) for q in anchored)

        # the best-supported description of a molecule is the view the others fold into
        for be, a in sorted(self.foreign, key=lambda t: -len(t[1].reads)):
            pcs = a.path.pieces
            view = None
            for k, pc in enumerate(pcs):
                if not _is_host(pc, self.contig) or k == 0 or k == len(pcs) - 1:
                    continue
                if _is_host(pcs[k - 1], self.contig) or _is_host(pcs[k + 1], self.contig):
                    continue
                in_band = abs(pc.r_st - (be[0] + 1)) <= tol if be[1] == "L" else abs(pc.r_en - be[0]) <= tol
                if not in_band or not (left_edge(pc.r_st, pc.r_en) and right_edge(pc.r_st, pc.r_en)):
                    continue
                if be[1] == "L":
                    view = Allele(self.contig, pc.r_st - 1, "L", list(a.reads), a.windows, a.cons[:pc.q_en], pc.q_st, a.ident)
                else:
                    view = Allele(self.contig, pc.r_en, "R", list(a.reads), a.windows, a.cons[pc.q_st:], pc.q_en - pc.q_st, a.ident)
                view.path = self.walk(view, expect_r=view.expect if be[1] == "R" else None,
                                      expect_l=view.expect if be[1] == "L" else None)
                edge = view.path.jl if be[1] == "L" else view.path.jr
                if (view.path.anchoring != ("one_sided_L" if be[1] == "L" else "one_sided_R") or edge is None
                        or abs(edge - view.expect) > REP_MIN):
                    view = None
                    continue
                view.note = f"one-sided view of a molecule carrying a second event beyond the host block {pc.r_st}-{pc.r_en}"
                break
            if view is None:
                self.emit(a.path, a.reads, ident=a.ident, by="foreign_walk", windows=_windows_of(a))
                continue
            # the molecule's other carriers at this edge (cells without the second event) and its views from the
            # band's other breakends are the same view
            for b in self.one_sided:
                if b.used or b.side != view.side or not b.cons:
                    continue
                core = _core_within(b, view.path)
                if core is None or not (2 * len(set(b.reads) & set(view.reads)) >= len(b.reads)
                                        or _fits_inside(core, view.path.seq, b.ident[0] or 0.99)):
                    continue
                b.used = True
                view.reads = list(dict.fromkeys(view.reads + b.reads))
                view.windows = {**b.windows, **view.windows}
            self.one_sided.append(view)
            self.log(f"{self.contig}:{be[0]}{be[1]}: {len(a.reads)} read(s) of a molecule anchored in host at neither end "
                     f"are a view of this breakend: {view.note}")

    def resolve_one_sided(self) -> None:
        pp = self.prof_parent
        t0 = time.perf_counter() if pp is not None else 0.0
        self.cis_views()
        if pp is not None:
            pp["cis_views"] = time.perf_counter() - t0; t0 = time.perf_counter()
        self.absorb_views()
        if pp is not None:
            pp["absorb_views"] = time.perf_counter() - t0; t0 = time.perf_counter()
        R = [a for a in self.one_sided if a.side == "R"]
        Lc = [a for a in self.one_sided if a.side == "L"]
        # (1) pairing by sequence: the R allele's tail and the L allele's tail overlap (bridge.bridge_tails), the
        # overlap outside every sequence --ref carries more than once (M145) and the joined sequence holding no
        # unproven copy of itself (M57)
        cands = []
        for i, r in enumerate(R):
            if r.used:
                continue
            for j, l in enumerate(Lc):
                if l.used:
                    continue
                d = l.pos - r.pos
                if d < -self.clip_tol or d > self.bridge_window:
                    continue
                rt, lt = self.ref.trim_tail(r.tail, "R", self.contig, r.pos), self.ref.trim_tail(l.tail, "L", self.contig, l.pos + 1)
                if len(rt) < REP_MIN or len(lt) < REP_MIN:
                    continue
                fl = self.cref[max(0, r.pos - 2000):r.pos]
                fr = self.cref[l.pos:l.pos + 2000]
                br = bridge_tails({"r": rt}, {"l": lt}, flank_l=fl or None, flank_r=fr or None)
                if br is None:
                    continue
                if self.ref.seq_is_shared(br.overlap_seq) or overlap_is_shared(self.pool, br.seq, br.r_start, br.r_start + br.overlap, fl, fr):
                    # round 14 (b) / M145: the overlap is sequence the genome carries twice or more, or sequence the
                    # pool's reads carry in another context (an element's own sequence, with a copy wherever it is in
                    # the metagenome): any two molecules carrying the element overlap there, so the two tails are not
                    # shown to be one molecule (2256_C REP 451295, 2678_C INS 48228 / REP 983293, 543_C REP 1484906)
                    self.log(f"overlap of {br.overlap} bp between {self.contig}:{r.pos} and {l.pos} lies inside a sequence "
                             f"the genome carries more than once or the reads carry in another context: refused")
                    continue
                from .candidates import _unproven_copy
                why = _unproven_copy(br.seq, {"r": rt}, {"l": lt}, None, self.ref, self.contig, r.pos, l.pos)
                if why:
                    self.log(f"{self.contig}:{r.pos}-{l.pos}: {why}")
                    continue
                cands.append((br.overlap, -abs(d), i, j, br))
        if pp is not None:
            pp["bridge_candidates"] = time.perf_counter() - t0; t0 = time.perf_counter()
        bridged: dict = {}                        # (R allele id, L allele id) -> Bridge of the pairs made
        for shared in (False, True):
            # first one-to-one, longest overlap first; then a free allele whose tail overlaps an already paired
            # partner's tail: the junction belongs to two alleles (2678_C 27406: an IS copy with an element inserted
            # near its end in some cells and the element in place of the IS in others)
            for ov, _, i, j, br in sorted(cands, key=lambda t: (-t[0], t[1])):
                r, l = R[i], Lc[j]
                if (r.used and l.used) or (not shared and (r.used or l.used)):
                    continue
                hap = self.cref[max(0, r.pos - FLANK):r.pos] + br.seq + self.cref[l.pos:l.pos + FLANK]
                p = describe(hap, self.contig, self.ref, hint_lo=r.pos + 1, hint_hi=l.pos + 1, expect_r=r.pos, expect_l=l.pos + 1)
                if p.anchoring != "two_sided":
                    continue
                note = f"bridged overlap={br.overlap} id={br.identity} dangle={br.dangle_r},{br.dangle_l}"
                if shared:
                    note += f"; junction {'L ' + str(l.pos + 1) if r.used is False else 'R ' + str(r.pos)} shared with another allele"
                r.used = l.used = True
                bridged[(id(r), id(l))] = br
                bw: dict = {}
                _add_windows(bw, r); _add_windows(bw, l)
                # M147: the closure's evidence is the reads crossing the meeting window (the tails' overlap) on the
                # joined haplotype, here the two alleles' own reads (big-events has no pool)
                o_st = min(r.pos, FLANK) + br.r_start
                crossing = meeting_reads(place_reads(hap, bw), o_st, o_st + br.overlap)
                for row in self.emit(p, list(dict.fromkeys(r.reads + l.reads)), ident=_combine_ident(r.ident, l.ident),
                                     by="bridged_allele", fars={r.far, l.far} - {None}, extra_status=note,
                                     support_r=len(r.reads), support_l=len(l.reads), windows=bw):
                    row["closure_reads"] = crossing
        # the second kind of sharing: a free tail lying at its end of a bridged pair's insert (an R tail a prefix of
        # it, an L tail a suffix) without reaching the partner's tail: nominated as a pair with the shared allele
        for (rid, lid), br in list(bridged.items()):
            r0 = next(a for a in R if id(a) == rid); l0 = next(a for a in Lc if id(a) == lid)
            for r in R:
                if r.used or abs(r.pos - r0.pos) > self.bridge_window:
                    continue
                rt = self.ref.trim_tail(r.tail, "R", self.contig, r.pos)
                if len(rt) >= REP_MIN and _tail_matches(rt, br.seq, "R", min_identity=self.allele_identity):
                    r.used = True
                    row = self.pair_row(r, l0, l0.pos - r.pos)
                    row["paired_by"] = "shared"; row["shared_free"] = "R"
                    row["status"] = f"tail lies at the start of the allele bridged at {r0.pos}: L junction {l0.pos + 1} shared with that pair"
                    self.rows.append(row)
            for l in Lc:
                if l.used or abs(l.pos - l0.pos) > self.bridge_window:
                    continue
                lt = self.ref.trim_tail(l.tail, "L", self.contig, l.pos + 1)
                if len(lt) >= REP_MIN and _tail_matches(lt, br.seq, "L", min_identity=self.allele_identity):
                    l.used = True
                    row = self.pair_row(r0, l, l.pos - r0.pos)
                    row["paired_by"] = "shared"; row["shared_free"] = "L"
                    row["status"] = f"tail lies at the end of the allele bridged at {r0.pos}: R junction {r0.pos} shared with that pair"
                    self.rows.append(row)
        if pp is not None:
            pp["bridge_emit"] = time.perf_counter() - t0; t0 = time.perf_counter()
        # an allele whose tail already runs into a placed block of this contig is a junction to known host (a host
        # segment longer than the reads, an inversion junction, a back-jump): its far side is no unknown waiting for a
        # partner, so it is never nominated by geometry - it stays the one-sided row naming its far anchor, and
        # refine's linker (translocation.link_walks) joins two such junctions that bound one segment (until
        # 2026-10-05 an inversion's two junctions were nominated as a 10 kb REP_PAIR)
        adjacency = lambda a: a.path is not None and a.path.far_anchor is not None and a.path.far_anchor[0] == self.contig
        R = [a for a in R if not adjacency(a) or a.used]
        Lc = [a for a in Lc if not adjacency(a) or a.used]
        # (2a) alleles of one breakend whose far material agrees are ONE junction to the pairing. alleles_at separates
        # a breakend's reads by their near side too (one allele = one molecule), so carriers of one insertion that
        # differ by a cis event upstream are two alleles with the same tail (prophage_s1 21410: the IS_1030 at 17715
        # in two of the insertion's three cells). Paired one at a time, the closest by distance took the partner and
        # step (2c) gave the other a second row with the same partner: one event, two rows, two read sets (the graph
        # then kept either). The partner's walk joins the material whichever near haplotype carries it.
        units: list = []
        R, Lc = self._junction_units(R, units), self._junction_units(Lc, units)
        # (2) pairing by distance: two unpaired alleles facing each other within pair_window are nominated as one
        # pair whose walks must join the two junctions (the extension's job); two single reads at one junction base
        # are two reads of that junction and pair; otherwise each side needs min_support of its own
        free_r = [a for a in R if not a.used]
        free_l = [a for a in Lc if not a.used]
        pairs = []
        for i, r in enumerate(free_r):
            for j, l in enumerate(free_l):
                d = l.pos - r.pos
                if -REP_MIN <= d <= self.pair_window:
                    pairs.append((abs(d), i, j))
        used_r, used_l = set(), set()
        dist_pairs = []
        for d, i, j in sorted(pairs):
            if i in used_r or j in used_l:
                continue
            r, l = free_r[i], free_l[j]
            linked = bool(set(r.reads) & set(l.reads))
            if not linked and len(r.reads) < self.min_support and len(l.reads) < self.min_support and d >= REP_MIN:
                continue
            used_r.add(i); used_l.add(j); r.used = l.used = True
            self.rows.append(self.pair_row(r, l, d))
            dist_pairs.append((r, l))
        # (2c) a second allele of a breakend just paired by distance shares that pair's other side: two alleles of one
        # junction with one partner (2678_C 970482: an element with and without a 1.7 kb block, one L cluster whose
        # tails fit both ends). Each pair is walked; a closure is the walks' to prove, and the pair no walk joins
        # returns its free side alone (finddel extend). Until 2026-10-05 the extension's allele branch walked every tail
        # cluster of a row; big-events now separates the alleles, so the hypothesis is written here. An allele with
        # the paired allele's far material is no second allele: (2a) made it part of that junction.
        for a in [x for x in R + Lc if not x.used and len(x.reads) >= self.min_support]:
            for r0, l0 in dist_pairs:
                own, other = (r0, l0) if a.side == "R" else (l0, r0)
                if abs(own.pos - a.pos) > REP_MIN:
                    continue
                a.used = True
                row = self.pair_row(a, l0, l0.pos - a.pos) if a.side == "R" else self.pair_row(r0, a, a.pos - r0.pos)
                row["paired_by"] = "shared"; row["shared_free"] = a.side
                row["status"] = (f"second allele of junction {a.side} {a.pos}: paired with the partner of the allele paired "
                                 f"there by distance; the walks must join the two junctions")
                self.rows.append(row)
                break
        # (2b) target-site-duplication geometry (M55, 2026-10-04): an element integrated at a direct repeat O reads
        # hl O body O hr, so its L reads re-enter |O| bp BEFORE the R junction. Beyond REP_MIN distance proves
        # nothing; the geometry only NOMINATES one tentative pair the walks must join (cmd_extend splits it back
        # otherwise). Closest first, each allele in one pair, two alleles below min_support sharing no read apart.
        free_r = [a for a in R if not a.used]
        free_l = [a for a in Lc if not a.used]
        tsd = sorted((r.pos - l.pos, i, j) for i, r in enumerate(free_r) for j, l in enumerate(free_l)
                     if -self.clip_tol <= l.pos - r.pos < -REP_MIN)
        used_r, used_l = set(), set()
        for d, i, j in tsd:
            if i in used_r or j in used_l:
                continue
            r, l = free_r[i], free_l[j]
            if len(r.reads) < self.min_support and len(l.reads) < self.min_support and not set(r.reads) & set(l.reads):
                continue
            used_r.add(i); used_l.add(j); r.used = l.used = True
            row = self.pair_row(r, l, l.pos - r.pos)
            row["paired_by"] = "tsd"
            row["status"] = (f"tentative pair: L junction {d} bp before R, the reference {l.pos + 1}-{r.pos} would be "
                             f"duplicated on both sides of the insert (target-site duplication / att core); the walks "
                             f"must join the two junctions")
            self.rows.append(row)
        for u, members in units:
            if u.used:
                for m in members:
                    m.used = True
        if pp is not None:
            pp["distance_pairing"] = time.perf_counter() - t0; t0 = time.perf_counter()
        # (3) one-sided rows with their consensus tail as the PARTIAL seed (adjacencies included); an unpaired
        # junction of (2a) returns to its alleles, each its own molecule
        for a in [x for x in self.one_sided if x.side in ("R", "L")]:
            if a.used:
                continue
            a.used = True
            self.emit(a.path, a.reads, ident=a.ident, by="junction_consensus", windows=_windows_of(a), fars={a.far} - {None})
        if pp is not None:
            pp["one_sided_rows"] = time.perf_counter() - t0

    def _junction_units(self, alleles: list, units: list) -> list:
        """The free alleles of one side grouped into pairing units (step (2a) of resolve_one_sided): an allele joins
        a unit when it sits within REP_MIN (junction noise) of every member and its tail fits every member's tail at
        the junction end (`_tail_matches` over the shorter tail, the junction offset as `shift`: the test bridge
        pairing and the shared-allele pass apply). Every member, not a representative: a short tail fits both an
        element with and without an internal block (2678_C 970482), so a unit holding a short tail would otherwise
        chain the two. An allele fitting two units is evidence for neither and stays its own. A unit of several
        alleles is a new Allele with the best-supported member's consensus and position and every member's reads
        (longest window first) and windows; (unit, members) is appended to `units`. Used alleles pass unchanged."""
        out = [a for a in alleles if a.used]
        fits = lambda a, b: (abs(a.pos - b.pos) <= REP_MIN and not _two_materials(a, b, self.allele_identity)
                             and _tail_matches(a.tail, b.tail, a.side, min_identity=self.allele_identity, shift=a.pos - b.pos))
        groups: list = []
        for a in sorted((a for a in alleles if not a.used), key=lambda a: (-len(a.reads), -len(a.tail))):
            hit = [g for g in groups if all(fits(a, b) for b in g)]
            if len(hit) == 1:
                hit[0].append(a)
            else:
                groups.append([a])
        for g in groups:
            if len(g) == 1:
                out.append(g[0])
                continue
            rep = g[0]
            windows = {}
            for m in reversed(g):
                windows.update(m.windows)
            reads = sorted(dict.fromkeys(n for m in g for n in m.reads), key=lambda n: -len(windows.get(n, ('',))[0]))
            meds = [(m.ident[0], len(m.reads)) for m in g if m.ident[0] is not None]
            mins = [m.ident[1] for m in g if m.ident[1] is not None]
            maxs = [m.ident[2] for m in g if m.ident[2] is not None]
            ident = (round(sum(v * w for v, w in meds) / sum(w for _, w in meds), 4) if meds else None,
                     min(mins) if mins else None, max(maxs) if maxs else None)
            u = Allele(rep.contig, rep.pos, rep.side, reads, windows, rep.cons, rep.jc, ident, rep.path,
                       list(rep.events), rep.by, rep.note, far=rep.far)
            self.log(f"{self.contig}:{rep.pos} {rep.side}: {len(g)} alleles of one far material "
                     f"({'+'.join(str(len(m.reads)) for m in g)} reads) pair as one junction")
            units.append((u, g))
            out.append(u)
        return out

    def pair_row(self, r: Allele, l: Allele, d: int) -> dict:
        contig = self.contig
        del_len = max(l.pos - r.pos, 0)
        is_ins = del_len < REP_MIN
        reads = list(dict.fromkeys(r.reads + l.reads))
        rt, lt = r.tail, l.tail
        row = dict(contig=contig, start=r.pos if is_ins else r.pos + 1, end=r.pos if is_ins else l.pos,
                   type="INS_PAIR" if is_ins else "REP_PAIR",
                   size=(len(rt) + len(lt)) if is_ins else del_len, ins_size=len(rt) + len(lt),
                   support=len(reads), support_l=len(r.reads), support_r=len(l.reads),
                   edge=self.edge(contig, r.pos, l.pos + 1),
                   id_median=_combine_ident(r.ident, l.ident)[0], id_min=_combine_ident(r.ident, l.ident)[1],
                   id_max=_combine_ident(r.ident, l.ident)[2],
                   reads=",".join(reads[:MAX_READ_NAMES]), status="breakpoints paired by distance; the walks must join the two junctions",
                   paired_by="distance", junction_r=r.pos, junction_l=l.pos + 1, shared_free="", partners="", inner="",
                   site_id="", allele="", hub=0, hub_partners="", path="", anchoring="", far_anchor="", source="",
                   source_strand="", host_derived=0, hap_group="", alt_seq="")
        if self.fa is not None:
            st, en = row["start"], row["end"]
            for side, t, a in (("R", rt, r), ("L", lt, l)):
                if t:
                    self.fa.write(f">{contig}:{st}-{en} {row['type']} PARTIAL side={side} allele=1/1 reads={len(a.reads)} len={len(t)} read={a.reads[0]} by=consensus{confseq.conf_word(t)}\n{t}\n")
        return row


def _voted_events(path, events: list, per_event: list, windows: dict, ref_fetch=None) -> list:
    """Each insertion / replacement of a described molecule with its material voted by ALL its own reads
    (`per_event`: the reads crossing its junctions, both junctions' alleles; `_vote_event`)."""
    return [_vote_event(path, ev, own["reads"], windows, ref_fetch) for ev, own in zip(events, per_event)]


def _revote_row(r: dict, reads: list, windows: dict, fa=None, ref_fetch=None) -> None:
    """A row whose event's reads grew after emit (a view of the molecule from another group, absorb_views; the rows
    of one event merged, merge_same_event_rows): its material voted again by all of them (`_vote_event` on the event
    as described), the new ALT exported to `fa` (rows_from_path's header) and pointed at by `alt_seq`."""
    if r.get("_raw_event") is None or r.get("_path") is None or r.get("_event") is None:
        return
    r["_windows"] = windows
    ev = _vote_event(r["_path"], r["_raw_event"], reads, windows, ref_fetch)
    if ev.alt == r["_event"].alt and ev.type == r["_event"].type:
        return
    if ev.type != r["_event"].type:                     # the voted material reads the skipped bases as homology
        r.update(type=ev.type, start=ev.start, end=ev.end, junction_r=ev.jr, junction_l=ev.jl,
                 status=(str(r.get("status") or "") + "; voted ALT holds the skipped bases: INS").lstrip("; "))
    r["_event"] = ev
    r["alt_seq"], r["ins_size"] = _seq_id(ev.alt), ev.ins_size
    if ev.type == "INS":
        r["size"] = ev.ins_size
    if fa is not None:
        by = r.get("_by") or "junction_consensus"
        fa.write(f">{r['contig']}:{ev.start}-{ev.end} {ev.type} ins_size={ev.ins_size} del_size="
                 f"{0 if ev.type == 'INS' else ev.end - ev.start + 1} reads={r['support']} by={by}\n{ev.alt}\n")


def _vote_event(path, ev, reads: list, windows: dict, ref_fetch=None):
    """The event with its material voted by `reads` (`haplotype.material_vote`: every read placed once on one frame),
    not the bases of the haplotype it was described on - one breakend allele's consensus, a bridged pair of tails or
    one crossing read. The appended overlap bases of a target-site duplication (M55: reference bases after the
    material) stay; an array's net operation (M67), whose ALT joins materials that are not one stretch of the
    haplotype, keeps its spelling. `ev` is the event as described (its ALT the haplotype's material)."""
    mat = path.seq[ev.q_st:ev.q_en]
    if ev.type not in ("INS", "REP") or not ev.alt or ev.merged > 1 or not ev.alt.upper().startswith(mat.upper()):
        return ev
    # M195 (part 3a, 2026-11-06): the appended overlap bases are the haplotype's copy at the start of the next anchor
    # (part 2), one stretch of the haplotype with the material: voted with it. A bridged allele's haplotype carries
    # the REFERENCE flank from the re-entry base (sau E0014 1606121: a 70 bp copy every read disagrees with), a
    # crossing-read closure one read's errors (kpn SRR32375298 2304405: 2 errors in 213 bp stopped the exact suffix
    # 197 bp short); either way the exact suffix then found bases no read has and moved the record.
    extra = len(ev.alt) - len(mat)
    q_en = ev.q_en + extra if extra > 0 and path.seq[ev.q_en:ev.q_en + extra].upper() == ev.alt[len(mat):].upper() else ev.q_en
    new = material_vote(path.seq, ev.q_st, q_en, {n: windows[n] for n in reads if n in windows})
    if not new or new == path.seq[ev.q_st:q_en].upper():
        return ev
    alt = new + ev.alt[q_en - ev.q_st:]
    ev2 = replace(ev, alt=alt, ins_size=len(alt))
    # the spelling follows the material that is written: d < REP_MIN skipped reference bases that the VOTED material
    # holds at its ends are junction homology, as `_departure` reads them on the described material (grid v4
    # main_af1.0_d20_s6 817895, 2026-10-07: the consensus differed from the 4 skipped bases GAAT by one base, the
    # vote of 46 reads ended the insert with GAAT, and the record was a REP 817896-817899 whose haplotype is exactly
    # the truth's 10 kb INS)
    d = ev.end - ev.start + 1
    if ev.type == "REP" and 0 < d < REP_MIN and ref_fetch is not None and ev.alt.upper() == mat.upper():
        k = homology_split((ref_fetch(path.contig, ev.start - 1, ev.end) or "").upper(), alt)
        if k is not None:
            a = ev.start - 1 + k
            ev2 = replace(ev2, type="INS", start=a, end=a, alt=alt[k:len(alt) - (d - k)],
                          ins_size=len(alt) - d, jr=a, jl=a + 1, q_st=ev.q_st + k, q_en=ev.q_en - (d - k))
    return ev2


def _min_ident(a: tuple, b: tuple) -> Optional[float]:
    """The lower of two median identities (the error budget of the noisier read set), None when neither is known."""
    vals = [float(v[0]) for v in (a, b) if v and v[0] is not None and v[0] == v[0]]
    return min(vals) if vals else None


def _ident_of(reads: list, ident_of: dict, fallback: tuple) -> tuple:
    """(median, min, max) alignment identity over `reads` (signals.py's per-read identity), else `fallback`."""
    vals = [ident_of[r] for r in reads if ident_of.get(r) is not None]
    return (round(median(vals), 4), round(min(vals), 4), round(max(vals), 4)) if vals else fallback


def _combine_ident(a: tuple, b: tuple) -> tuple:
    out = []
    for k, fn in ((0, None), (1, min), (2, max)):
        vals = [v for v in (a[k], b[k]) if v is not None]
        out.append((fn(vals) if fn else round(sum(vals) / len(vals), 4)) if vals else None)
    return tuple(out)


def _add_windows(acc: dict, a: Allele) -> None:
    """The allele's window of each of its reads, appended to acc[read] (a read of two alleles has two windows)."""
    for n in a.reads:
        w = a.windows.get(n)
        if w is not None and w not in acc.setdefault(n, []):
            acc[n].append(w)


def _windows_of(a: Allele) -> dict:
    acc: dict = {}
    _add_windows(acc, a)
    return acc


def _group_windows(g: Group, sig: pd.DataFrame, seqs: dict, ref_seq: str, bam, contig: str, fetch, gap_rules,
                   by_read: Optional[SignalsByRead] = None) -> tuple:
    """(windows, own, placed) of one breakend group: from the BAM (each breakend's reads, then every cluster read at
    its own breakend) or, without one, rebuilt from the signals table (placed None: signals' rows obey rule A)."""
    own: dict = {}
    placed: Optional[dict] = None
    if bam is not None:
        windows, placed = {}, {}
        for be in g.breakends:
            windows[be], own[be], placed[be] = windows_from_bam(bam, contig, be[0], be[1], fetch=fetch, gap_rules=gap_rules)
        _add_cluster_reads_from_bam(windows, own, bam, g, sig, fetch=fetch, gap_rules=gap_rules, by_read=by_read,
                                    placed=placed)
        # a read the clusters name but the fetch missed (a hard-clipped supplementary) adds nothing
    else:
        windows = windows_from_signals(g, sig, seqs, ref_seq, own=own)
    return windows, own, placed


# The parent's state for the group workers of molecules_from_junctions: inherited by fork, never pickled (the
# reference index, the signals table and the Walker's parameters stay shared copy-on-write).
_FORK: dict = {}


def _group_worker_init() -> None:
    """A forked worker opens its own BAM and FASTA handles: a pysam handle shares its file offset with the parent's
    after fork, and two processes reading through one offset corrupt each other's reads."""
    import pysam
    c = _FORK
    c["bam"] = pysam.AlignmentFile(c["bam_path"]) if c.get("bam_path") else None
    ri = c["ref_index"]
    if getattr(ri, "_fa", None):
        ri._fa = None                       # RefIndex reopens its FastaFile on the next fetch


def _group_worker(k: int) -> tuple:
    """Walker.group of group k in a worker: the group's rows, one-sided and foreign alleles, the FASTA records and the
    log lines it wrote, in the order it wrote them (the parent appends them in group order)."""
    from . import haplotype
    c = _FORK
    haplotype._MSA_SLOTS = c["slots"]
    haplotype._MSA_HELPERS = c["helpers"]
    c["slots"].acquire()                    # this worker's own CPU slot; free slots let a group's MSAs run side by side
    try:
        return _run_group(c, k)
    finally:
        c["slots"].release()


def _run_group(c: dict, k: int) -> tuple:
    """(k, rows, one-sided alleles, foreign alleles, FASTA text, log lines, profile row or None)."""
    import io
    logs: list = []
    buf = io.StringIO() if c["fa"] is not None else None
    W = Walker(c["contig"], c["ref_index"], c["ref_seq"], c["edge_fn"], buf, *c["walker_args"], log=logs.append)
    W.ident_of, W.breakends = c["ident_of"], c["breakends"]
    g = c["groups"][k]
    if c.get("profile"):
        _prof_begin(c["contig"], g)
    t0 = _pt()
    windows, own, placed = _group_windows(g, c["sig"], c["seqs"], c["ref_seq"], c["bam"], c["contig"], c["fetch"],
                                          c["gap_rules"], c.get("by_read"))
    _prof_add("fetch", t0)
    W.group(g, windows, W.ident_of, own, placed)
    prow = _prof_end(windows, W.ident_of) if _PROF is not None else None
    return k, W.rows, W.one_sided, W.foreign, (buf.getvalue() if buf is not None else ""), logs, prow


def _groups_in_workers(W: "Walker", groups: list, threads: int, prof_rows: Optional[list] = None,
                       profile_path: Optional[str] = None, **kw) -> None:
    """Walker.group of every group in a pool of forked workers, the results appended to W in group order. Groups
    are handed out largest first (the reads of their junctions: a hotspot group costs minutes, most cost a second),
    so the pool does not wait on one heavy group at the end; the order of the appended results is the groups'.
    `prof_rows` (--profile): the workers' profile rows, appended in group order too and written to `profile_path` as
    they arrive (a run killed by the kernel leaves the rows of the groups that finished)."""
    import multiprocessing
    import sys
    # build the lazy indexes once, before the fork; the pool (M145's context test, `overlap_is_shared`) is used only
    # by resolve_one_sided in the parent after the workers return (the workers' Walkers carry no pool)
    for name in ("idx", "all_chains", "scan_idx"):
        getattr(W.ref, name, None)
    if W.fa is not None:
        W.fa.flush()
    sys.stderr.flush()
    _FORK.clear()
    _FORK.update(kw, contig=W.contig, ref_index=W.ref, ref_seq=W.cref, edge_fn=W.edge, fa=W.fa, groups=groups,
                 ident_of=W.ident_of, breakends=W.breakends, profile=prof_rows is not None,
                 slots=multiprocessing.get_context("fork").Semaphore(threads),   # the run's CPU slots
                 helpers=threads - 1)                                            # free slots one group can ever hold
    cost = [sum(len(j.reads) for j in g.junctions) + len(g.breakends) for g in groups]
    order = sorted(range(len(groups)), key=lambda k: (-cost[k], k))
    done: dict = {}
    nxt = 0
    # concurrent.futures, not multiprocessing.Pool: a worker killed by the kernel (OOM, the user cgroup's memory cap:
    # SIGKILL) makes Pool replace it and wait forever for the group it held, so a run hangs holding its index memory;
    # the executor marks itself broken and every pending future raises BrokenProcessPool, so the run stops at once.
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool
    ex = ProcessPoolExecutor(min(threads, len(groups)), mp_context=multiprocessing.get_context("fork"),
                             initializer=_group_worker_init)
    try:
        pending = {ex.submit(_group_worker, k) for k in order}     # handed out in this order (FIFO call queue)
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                try:
                    res = fut.result()
                except BrokenProcessPool as e:
                    raise RuntimeError(f"big-events: a group worker of contig {W.contig} died (killed by a signal, "
                                       "e.g. out of memory); no output was written for this contig") from e
                k, rows, one_sided, foreign, text, logs = res[:6]
                done[k] = (rows, one_sided, foreign, text, logs, res[6] if len(res) > 6 else None)
            while nxt in done:
                rows, one_sided, foreign, text, logs, prow = done.pop(nxt)
                W.rows.extend(rows)
                W.one_sided.extend(one_sided)
                W.foreign.extend(foreign)
                if text:
                    W.fa.write(text)
                for m in logs:
                    W.log(m)
                if prof_rows is not None and prow is not None:
                    prof_rows.append(prow)
                    if profile_path:
                        write_profile_rows(profile_path, [prow])
                nxt += 1
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        _FORK.clear()


def molecules_from_junctions(sig: pd.DataFrame, junctions: list, ref_index, ref_seq: str, seqs: dict, edge_fn, fa,
                             min_support: int, clip_tol: int, pair_window: int, bridge_pair_window: int,
                             bam=None, allele_identity: float = 0.98, log=None, threads: int = 1,
                             bam_path: Optional[str] = None, sa_min_identity: Optional[float] = None,
                             profile: Optional[str] = None, pool=None) -> list:
    """The rows of one contig from its junctions (module docstring). `pool` = the read pool of M145's context test
    (`pool.overlap_is_shared`, resolve_one_sided); None = no reads, no overlap is refused as shared. `sig` = the contig's signal rows, `seqs` the
    contig's {(read, kind, pos): sequence} (candidates.load_seqs), `bam` an open AlignmentFile or None.

    `threads` > 1 runs Walker.group of the breakend groups in forked worker processes (`bam_path` = the BAM the
    workers open; with `bam` and no path the groups run in this process): a group reads nothing another group
    wrote (it only appends rows, one-sided and foreign alleles, FASTA records and log lines), so each worker
    returns those and the parent appends them in group order - the output is the sequential run's, byte for byte.
    resolve_one_sided and the merge, which read every group, stay in the parent. The reference indexes the workers
    use are built before the fork (shared, never once per worker: the whole-assembly index of a real sample is tens
    of GB). `profile`: a TSV path; one row per breakend group and footer rows of the parent-only phases are appended
    to it (PROFILE_COLUMNS; the output does not depend on it)."""
    global _PROF_IDENTITY
    if not junctions:
        return []
    contig = junctions[0].contig
    prof_rows: Optional[list] = [] if profile else None
    parent: dict = {}
    if profile:
        _PROF_IDENTITY = sa_min_identity
        t0 = time.perf_counter()
        for name in ("idx", "all_chains", "scan_idx"):      # the lazy indexes, timed on their own
            getattr(ref_index, name, None)
        parent["index_build"] = time.perf_counter() - t0
    ident_of: dict = {}
    for row in sig[sig.identity.notna()].itertuples(index=False):
        ident_of.setdefault(row.read_id, float(row.identity))
    W = Walker(contig, ref_index, ref_seq, edge_fn, fa, min_support, clip_tol, pair_window, bridge_pair_window,
               allele_identity, log=log, pool=pool)
    W.ident_of = ident_of
    groups = list(group_junctions(junctions))
    fetch = lambda c, a, b: ref_seq[max(a, 0):max(b, 0)] if c == contig else None   # the read-level junction's reference
    # signals.py's SA rules, the analysis identity among them (the signals table's, M122)
    gap_rules = junction_rules(sa_min_identity, block_is_repeat=getattr(ref_index, "block_is_repeat", None))
    W.breakends = {s: sorted({be[0] for g in groups for be in g.breakends if be[1] == s}) for s in ("R", "L")}
    by_read = SignalsByRead(sig) if bam is not None else None
    t_groups = time.perf_counter()
    if threads > 1 and len(groups) > 1 and (bam is None or bam_path):
        _groups_in_workers(W, groups, threads, prof_rows=prof_rows, profile_path=profile, sig=sig, seqs=seqs,
                           bam_path=bam_path if bam is not None else None,
                           fetch=fetch, gap_rules=gap_rules, by_read=by_read,
                           walker_args=(min_support, clip_tol, pair_window, bridge_pair_window, allele_identity))
    else:
        from . import haplotype
        import threading
        haplotype._MSA_SLOTS = threading.Semaphore(threads - 1) if threads > 1 else None   # this process holds one
        haplotype._MSA_HELPERS = threads - 1
        try:
            for g in groups:
                if prof_rows is not None:
                    _prof_begin(contig, g)
                t0 = _pt()
                windows, own, placed = _group_windows(g, sig, seqs, ref_seq, bam, contig, fetch, gap_rules, by_read)
                _prof_add("fetch", t0)
                W.group(g, windows, ident_of, own, placed)
                if prof_rows is not None:
                    prof_rows.append(_prof_end(windows, ident_of))
                    write_profile_rows(profile, prof_rows[-1:])
        finally:
            haplotype._MSA_SLOTS = None
            haplotype._MSA_HELPERS = 0
    if profile:
        parent["groups_wall"] = time.perf_counter() - t_groups
        W.prof_parent = parent
    t0 = time.perf_counter()
    W.resolve_one_sided()
    if profile:
        parent["resolve_one_sided"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = merge_same_event_rows(W.rows, ref_seq, identity=allele_identity, ident_of=ident_of, fa=fa)
    if profile:
        parent["merge_same_event_rows"] = time.perf_counter() - t0
        rows_ = [_prof_total_row(contig, prof_rows or [])]      # the group rows were written as they finished
        rows_ += [_prof_parent_row(contig, k, v) for k, v in parent.items()]
        write_profile_rows(profile, rows_)
        _PROF_IDENTITY = None
    return out


def _own(row) -> list:
    """The event a row reports: its own one when the row is one of several of a compound path, else the path's."""
    return [row["_event"]] if row.get("_event") is not None else row["_events"]


def merge_same_event_rows(rows: list, ref: Optional[str] = None, identity: float = 0.98,
                          ident_of: Optional[dict] = None, fa=None) -> list:
    """One event, one row: two-sided rows of one contig claiming the same event (haplotypes described from
    different breakend groups, closed by different crossing reads, or two molecules carrying one operation: an
    X-only carrier and a compound X + Y carrier, M32 / M78's one record per operation) are one row with the union of
    their reads - per junction where the rows carry their junctions' reads (`_left` / `_right`), with the identity
    statistics of that union (`ident_of`); the better supported row keeps its status and hap_group, and its event's
    material is voted again by the union of the rows' reads (`_vote_event`): the rows of one event are votes of their
    own reads, and keeping the better supported row's ALT let one read more in either row decide the ALT (cpr_s2
    202624: 13 + 13 reads, 12 of the second row's reads not in the first; hostblock_s2 345395, 14 + 13). The new
    ALT is exported to `fa` (rows_from_path's header) and the row's `alt_seq` points at it."""
    out, used = [], set()
    two = [k for k, r in enumerate(rows) if r.get("_events") and r["type"] not in ("FOREIGN",)]
    two.sort(key=lambda k: -int(rows[k]["support"]))
    for k in two:
        if k in used:
            continue
        used.add(k)
        r = rows[k]
        reads = list(r.get("_reads") or [x for x in str(r["reads"]).split(",") if x])
        group = [r]
        merged = False
        for k2 in two:
            if k2 in used:
                continue
            r2 = rows[k2]
            if _same_events(_own(r), _own(r2), ref, _min_ident((r.get("id_median"),), (r2.get("id_median"),)),
                            identity=identity, reach=min(r.get("_reach") or 0, r2.get("_reach") or 0) or None,
                            by_reads=_split_by_far_material(set().union(*(g.get("_far") or set() for g in group)),
                                                            r2.get("_far") or set())):
                used.add(k2); merged = True; group.append(r2)
                reads += list(r2.get("_reads") or [x for x in str(r2["reads"]).split(",") if x])
        if merged:                                   # an unmerged row keeps its own counts (the names are capped)
            reads = list(dict.fromkeys(reads))
            r["reads"], r["support"] = ",".join(reads[:MAX_READ_NAMES]), len(reads)
            if all("_left" in g for g in group):
                r["support_l"] = len(set(n for g in group for n in g["_left"]))
                r["support_r"] = len(set(n for g in group for n in g["_right"]))
            else:
                r["support_r"] = r["support_l"] = len(reads)
            if ident_of is not None:
                r["id_median"], r["id_min"], r["id_max"] = _ident_of(reads, ident_of, (r.get("id_median"), r.get("id_min"),
                                                                                         r.get("id_max")))
            win: dict = {}
            for g in group:
                for n, w in (g.get("_windows") or {}).items():
                    win.setdefault(n, w)
            _revote_row(r, list(dict.fromkeys(n for g in group for n in (g.get("_reads") or []))), win, fa,
                        (lambda c_, a_, b_: ref[max(a_, 0):b_]) if ref else None)
        out.append(r)
    for k, r in enumerate(rows):
        if k not in used:
            out.append(r)
    for r in out:
        for k in ("_events", "_reach", "_event", "_reads", "_mol_reads", "_left", "_right", "_path", "_raw_event", "_windows", "_by",
                  "_far"):
            r.pop(k, None)
    return out
