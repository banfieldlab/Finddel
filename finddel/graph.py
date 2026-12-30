"""The read-threaded junction graph (2026-10-05): ONE decision for every record of a site.

Why. Every false-positive mechanism of docs/FP_CATALOG.md that is a wrong READING of real junction reads (M72's
deletion to a bounded block, M74's compound insert, M76, M09, M27, the duplicate rows of one event, the split
operations of one relative haplotype M78, a satellite clip explained by its neighbour, two placements of one
deletion M64) was fixed by its own rule, each rule asking one partial question of one partial view of the reads.
Here the question is asked once, in the form the data has: a site is a small graph whose nodes are reference
segments and inserted sequences and whose edges are junctions; every candidate record is a WALK through that
graph; every read is a PATH; the records that stand are the smallest set of walks that explains every read's
path, each walk carried by at least min_support reads that fit it and nothing else as well.

The graph is built from what the generators propose (big-events' clusters, extend's walks, the translocation
pass, M78's groups): the walk of a DEL row is [left flank][right flank], of an INS row [left flank][insert][right
flank], of a compound haplotype the operations applied together, of a one-sided row [flank][known tail]. The
reference is a walk too. A read is translated into its fit against every walk within reach: edlib within the
read's OWN error budget (bridge.error_budget over its own identity), the whole read for a complete walk, the read
up to where the walk's knowledge ends for a one-sided one. A read decides only where it CROSSES a junction of a
walk (200 bp on each side with fewer than 50 inserted + deleted bases inside, the audit's rule); a read reaching
no junction of a walk says nothing about it.

The selection (``select``) is exact. Candidates are the walks, the reference always chosen; a read is assigned to
the chosen walk it fits best (most explained bases, then fewest edits); a walk's support is the reads that fit it
STRICTLY better than every other chosen walk and cross one of its junctions; a read fitting two chosen walks equally
is a tie and counts, at a junction it crosses, for every one of them when they ALL hold that junction (a compound
A + B and its member B at B's own junction: the read proves the junction whichever walk it is on, M-B 2026-10-08; two
alleles joining the same reference base from the same side with the same material, M180 2026-11-04: a junction is
PHYSICAL, `junction_keys`, not its per-row id) and for nobody otherwise (unrelated walks, the reference). Objective, smallest
first: the number of chosen walks (each worth 1, plus 0.001 per operation so a compound never beats its parts
for free), plus 1 / min_support + 0.02 for every read no chosen walk explains (explaining min_support reads is
worth one walk, fewer is not), plus 1e-6 per edit and per unexplained read base (a tie-break only). Constraint:
every chosen walk has at least min_support exclusive crossing reads. Two exact prunings first (a candidate with
fewer than min_support crossing fits can never be chosen; a compound candidate needs min_support reads fitting it
strictly better than every member alone), then branch and bound per INTERACTION GROUP (candidates sharing a
fitting read; groups are independent because the objective is a sum over reads) with a greedy start and a node
budget; the bound (the walks already paid for plus the reads that no remaining walk could explain) proves the
optimum on every group of the sets measured so far; `graph_note` says `exact` or `heuristic`.

Evidence per junction (haplotype first, 2026-10-05; shuai: "每个 junction 各要自己的证据"). A walk REQUIRES a set of
junction ids ((row, k): a deletion or duplication one, an insertion / replacement / inversion two, a pair row its R
and L form, a clip row one); its support is `walk_support` of the exclusive reads crossing them (`XJ[c][read, k]`, a
read spanning both junctions counts for both): the MINIMUM over the junctions, except that a row whose walks MET
(shuai 2026-10-08, R1: an overlap of the two walks, both landed and agreeing, a read crossing the whole event - the
closure its status records, `closure_evidence`) stands on the DISTINCT reads crossing any of its junctions, every
junction still needing one (2 + 1 and 1 + 1 at min support 2 stand, 2 + 0 does not; two one-sided breakpoints paired
by distance keep min_support at each). The same definition prunes the search (over the fitting reads), decides
feasibility (over the exclusive reads) and decides demotion. A row's walk that does not stand but is alive at some
junctions is DEMOTED: a one-sided walk per living junction (the reference up to the junction plus the walk's own
sequence beyond it, cut at the walk's next junction) joins the candidates, and when chosen the row is rewritten as
that one-sided breakpoint (`refine.one_sided_rewrite`, graph_status `demoted`, FILTER-free BND with the walk's tail):
a lone inversion junction, an insertion seen from one end, a pair with reads on one side. A one-sided walk is also
compounded with an event row on its host side (a read clipped at the junction that carries the neighbouring
operation fits neither alone). Every form carries ZONES - every candidate's event span and every mark, each widened
by MARGIN - and an indel run of a read inside a zone is never left out of a fit as "another event" (H5: an extra
unit copy left-aligned by the aligner to the unit's start, inside the duplication's span, fitted the walk of the
novel part alone).

Two more rules of the same series. COLLAPSE (B.5): two complete walks that are the same string within two reads'
noise over their allele (their cores aligned inside each other, whatever phase their junctions were written at)
are one walk, kept by the reads' edit vote - the smaller summed edits over the reads fitting both - and the loser's
rows are its duplicates (`collapse_walks`: circle s1 326222's two placements one base apart, the 1 bp-jitter double
records inside arrays; M64's "two placements of one deletion" and M67's "one net claim written as several
operations" are decided here and by the consensus walks big-events writes, their refine passes are gone). REMOTE
(B.7, M77): every row's own walk is indexed once per table, and a one-sided walk whose flank + tail maps into
another component's walk over its junction gets that walk as a candidate costing no operation (it is a record
elsewhere already): the one-sided row's reads were that walk's reads and the row is unsupported, graph_other naming
the walk (hostblock H2's stray BNDs at the block's source copy, 348174 / 414249).

What the graph does NOT do, and what still runs before it: whether a read belongs to this genome at all
(identity cutoffs, refine's placement / repeat verdicts, shared_segment_rows' foreign-read geometry) is a question
about the read, not about the graph; depth enters nothing (shuai: depth is not evidence); a hub longer than the
reads with no distinguishing difference (two copies identical over more than a read) is a place no read crosses,
and a walk ending there stays a lower bound, as before.

The graph is THE decision (shuai, 2026-10-05: "--graph decide 应该成为默认，而且应该只保留graph 的方法"): rows the
graph does not choose get refine_status `graph_unsupported` (or `graph_duplicate` when their crossing reads went to
a chosen walk at the same place) and are not printed; chosen multi-row walks become the HAP groups. The rules it
replaced (refine's explained_one_sided, the shadow haplotype competition of finddel/haplotypes.py, the earlier
`--graph off|shadow` modes) are gone; the generators that propose the walks stay. Only rows `finddel vcf` reports are
candidate walks: an INV_JUNCTION row (never a record by itself, candidates.py) can take no read from the clip at
the inversion's other junction (round 18 (u), M49).
"""
from __future__ import annotations

import hashlib
import re
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Optional

import edlib
import numpy as np
import pandas as pd
import pysam

from . import platform
from .bridge import error_budget
from .haplotype import LARGE, MARGIN, crosses  # the one crossing definition (audit W and LARGE)
from .molecules import MAX_READ_NAMES
from .refine import DEL_TYPES, HAP_GROUP, MIXED_DEFERRED, RC, _event_piece, _ins_resolver, one_sided_rewrite
from .signals import read_identity

CLIP_SLACK = 50         # a read's soft clip within this of a one-sided junction makes it a one-sided candidate
MIN_TAIL = 200          # a one-sided walk needs this much known tail
# the rows that can be walks: exactly the row types `finddel vcf` reports (vcf_out.VCF_TYPES). INV_JUNCTION is NOT
# among them (a lone inversion junction is never a record, candidates.py), so it is no candidate walk either: a
# clip at the inversion's other junction, the only trace of a low-AF inversion, must not lose its reads to it
# (round 18 (u), M49)
EVENT_TYPES = DEL_TYPES + ("INS", "REP", "INV", "DUP")
PAIR_TYPES = ("INS_PAIR", "REP_PAIR")
CLIP_TYPES = ("CLIP_R_ONLY", "CLIP_L_ONLY")
# refine's placement verdicts and the graph (round 28, 6a / 6b): a `repeat` row (both junctions inside repeat copies)
# has no walk of its OWN - refine's verdict is about the read's placement, which the graph does not re-ask - but its
# operation joins the compound walks with a neighbour (its piece enters the pairs, the groups and the reads' own paths
# of carried_sets): a compound is a candidate when one read fits it strictly better than every member that has a walk
# (for a pair: that read crossing a junction of every member row, decide_component), and a chosen compound prints
# the repeat row as its piece (vcf_out: a selected row prints whatever refine's verdict was). A `mixed` INS / REP row
# (one junction unique, the other in a repeat; refine.MIXED_DEFERRED) IS a candidate - refine annotates, the graph
# decides between its two-sided walk, its one-sided form at the unique junction and a compound with a neighbour, and
# the one-sided rewrite follows the decision (decide_table). A mixed DEL / pair row never arrives here: refine_row
# rewrites it one-sided (its two forms are one string).
NO_OWN_WALK = frozenset({"repeat"})
MIXED = "mixed"
FOREIGN = "FOREIGN"

COLUMNS = ("graph_status", "graph_hap", "graph_support", "graph_ref", "graph_other", "graph_af", "graph_group",
           "graph_note")
UNSUPPORTED = "graph_unsupported"
DUPLICATE = "graph_duplicate"
MAX_ROWS = 30            # rows per component; larger components are cut at their widest gaps
MAX_PAIRS = 40           # compound (two-row) candidates per component, by shared reads then support
MAX_GROUP = 6            # rows of one compound candidate
READ_CAP = 500           # reads per JUNCTION, by sha1(name)
NODE_BUDGET = 20000      # branch-and-bound evaluations per component before the best found is taken
ANALYSIS_BAR = 0.995     # a read's budget is never tighter than this identity (the analysis cutoff)
DUP_DIST = 1000          # an unchosen row whose crossing reads went to a chosen walk this close is a duplicate


def _partial_tails(partial: dict, contig: str, start: int, end: int, reads=None, tol: int = 50) -> dict:
    """The longest PARTIAL tail per side written for this row (finddel extend / big-events, header 'PARTIAL side=R|L'),
    among the records whose read is the row's (vcf_out.owned_partials)."""
    from .vcf_out import owned_partials
    out = {}
    for s, side, _allele, seq, _rid in owned_partials(partial, contig, (start, end), reads, tol=tol):
        if side not in out or len(seq) > len(out[side]):
            out[side] = seq
    return out


def _row_junctions(t: str, s: int, e: int) -> tuple[int, int]:
    """The row's reference junctions, 0-based (the junction lies between index - 1 and index)."""
    if t in ("INS", "INS_PAIR", "CLIP_R_ONLY"):
        return s, s
    if t == "CLIP_L_ONLY":
        return s - 1, s - 1
    return s - 1, e


def _row_span(df: pd.DataFrame, i) -> Optional[tuple[int, int]]:
    """The lowest and highest reference junction of a row (a FOREIGN walk: of its departures on the contig)."""
    if str(df.at[i, "type"]) == FOREIGN:
        ps = [p for _, p, _ in _ids_of(df, i)]
        return (min(ps), max(ps)) if ps else None
    return _row_junctions(str(df.at[i, "type"]), int(df.at[i, "start"]), int(df.at[i, "end"]))


def _clips(a) -> tuple[int, int]:
    """(left soft clip, right soft clip) of an alignment in read bases."""
    ct = a.cigartuples or []
    left = ct[0][1] if ct and ct[0][0] == 4 else 0
    right = ct[-1][1] if ct and ct[-1][0] == 4 else 0
    return left, right


def _clip_tails(reads: dict, t: str, s: int, own=None) -> dict:
    """A clip row's tails from its own reads (`own`, the row's read names): the longest soft clip at the junction on
    the row's side. Every read at the position was taken (the docstring said "its own reads", the code read all of
    `fetch_reads`), so two clip rows of one breakend - two alleles - got the same tail, the longer allele's: one walk,
    one row folded into the other as a duplicate and the kept row printed the other allele's reads (stress_circle s1
    849399: 24 + 22 reads of two tails as one 46-read BND, M116)."""
    out = {}
    own = set(own) if own is not None else None
    for a in (a for n, alns in reads.items() if own is None or n in own for a in alns):
        lclip, rclip = _clips(a)
        seq = a.query_sequence
        if t == "CLIP_R_ONLY" and rclip >= MIN_TAIL and abs(a.reference_end - s) <= CLIP_SLACK:
            tail = seq[len(seq) - rclip:]
            if len(tail) > len(out.get("R", "")):
                out["R"] = tail
        if t == "CLIP_L_ONLY" and lclip >= MIN_TAIL and abs(a.reference_start + 1 - s) <= CLIP_SLACK:
            tail = seq[:lclip]
            if len(tail) > len(out.get("L", "")):
                out["L"] = tail
    return out


def _reverse(seq: str) -> str:
    return seq.translate(RC)[::-1]


# --------------------------------------------------------------------------------------------------- junctions
# A junction id is (row, k): the k-th junction a row claims. Every candidate walk REQUIRES a set of junction ids and
# stands only when each of them has its own evidence (shuai, 2026-10-05: "每个 junction 各要自己的证据"): min_support
# exclusive crossing reads at each, or, for a row whose walks met (2026-10-08, R1), min_support distinct reads over its
# junctions with at least one at each (`walk_support`). A deletion or a tandem duplication
# is ONE junction (one adjacency: a read crossing it proves both reference positions at once, so its id carries
# both reference positions on the reference form); an insertion / replacement / inversion claims two (host|allele
# and allele|host); a pair row its R and its L form; a clip row the one it was made of.


def row_junction_ids(t: str, s: int, e: int, row) -> list:
    """[((row, k), 0-based reference position, host side)]: the position is the index the junction lies before
    (between index - 1 and index); the host side says on which side of the junction the row's walk continues in
    the reference ('R': the host is on the left and a carrier is clipped on its right; 'L': the host is on the
    right)."""
    if t in DEL_TYPES or t == "DUP":
        return [((row, 0), s - 1, "R"), ((row, 0), e, "L")]
    if t in ("INS", "INS_PAIR"):
        return [((row, 0), s, "R"), ((row, 1), s, "L")]
    if t in ("REP", "REP_PAIR", "INV", "INV_JUNCTION"):
        return [((row, 0), s - 1, "R"), ((row, 1), e, "L")]
    if t == "CLIP_R_ONLY":
        return [((row, 0), s, "R")]
    if t == "CLIP_L_ONLY":
        return [((row, 0), s - 1, "L")]
    return []


def foreign_departures(path: str, contig: str) -> list:
    """[(form position, 0-based reference position on `contig` or None)] of every internal boundary of a FOREIGN
    walk, read from its path string (haplotype.Path.to_string: `ref|rep:contig:start-end:strand`, `novel:n`). The
    form position is the boundary in the walk's own sequence (piece lengths from the path: within a few bases of
    the consensus, far inside the MARGIN a crossing read covers); the reference position is the host end of the
    piece facing the boundary (the piece before it, else the one after), the place the walk's reads are fetched."""
    pieces = []
    for tok in str(path).split("|"):
        f = tok.split(":")
        if f[0] == "novel":
            pieces.append((int(f[1]), None))
        elif len(f) == 4:
            a, b = (int(x) for x in f[2].split("-"))
            pieces.append((b - a + 1, (f[1], a, b, f[3])))
    out, n = [], 0
    for k in range(len(pieces) - 1):
        n += pieces[k][0]
        pos = None
        for loc, before in ((pieces[k][1], True), (pieces[k + 1][1], False)):
            if loc and loc[0] == contig:
                _, a, b, st = loc
                pos = (b if st == "+" else a - 1) if before else (a - 1 if st == "+" else b)
                break
        out.append((n, pos))
    return out


def _ids_of(df: pd.DataFrame, i) -> list:
    t = str(df.at[i, "type"])
    if t == FOREIGN:
        deps = foreign_departures(df.at[i, "path"], str(df.at[i, "contig"])) if "path" in df.columns else []
        return [((i, k), p, "R") for k, (_, p) in enumerate(deps) if p is not None]
    return row_junction_ids(t, int(df.at[i, "start"]), int(df.at[i, "end"]), i)


def _junction_map(df: pd.DataFrame, rows: list) -> dict:
    """{junction id: [reference positions]} of the rows, for marking other rows' junctions on a form."""
    out: dict = {}
    for i in rows:
        for jid, p, _ in _ids_of(df, i):
            out.setdefault(jid, []).append(p)
    return {k: sorted(set(v)) for k, v in out.items()}


def _event_span(t: str, s: int, e: int) -> tuple[int, int]:
    """The reference interval a row's operation touches, 0-based half-open ([s - 1, e] for an interval event, the
    point s for an insertion / clip): an indel run of a read placed inside it belongs to this site's decision."""
    if t in ("INS", "INS_PAIR", "CLIP_R_ONLY"):
        return s, s
    if t == "CLIP_L_ONLY":
        return s - 1, s - 1
    return s - 1, e


# ------------------------------------------------------------------------------------------------------- forms
@dataclass
class Form:
    """One sequence a read can be aligned against: a stretch of the reference with `pieces` applied. pieces =
    [(0-based ref start, 0-based ref end, allele, row)] sorted, non-overlapping; ref_lo = the reference position
    of the form's first base; the form holds the reference from ref_lo to the first piece, the pieces with the
    reference between them, and `tail_ref` bases after the last piece (or to ref_hi without pieces).
    `segments` = [(ref_s, ref_e, form_s, form_e, is_piece)] in form order (a tail of a one-sided form, which is no
    reference, is no segment); `marks` = {junction id: [form positions]}; `zones` = the form intervals (already
    widened by MARGIN) inside which an indel run of a read is this site's business (every candidate's event span
    and every mark): `_fit_with_minimap` never excludes a run there."""
    seq: str
    ref_lo: int
    ref_hi: int                       # the last reference position the form covers (exclusive), for reach
    pieces: list
    marks: dict                       # junction id -> [form positions of that junction]
    one_sided: Optional[str] = None   # 'R' / 'L': the form ends / starts with a known tail; fitted with a sub-read
    inverted: bool = False
    one_sided_ref: Optional[int] = None   # the 0-based reference position of the one-sided junction (R: the index
                                          # after the last host base = a.reference_end; L: the first host base)
    one_sided_mark: Optional[int] = None  # its form position
    segments: list = field(default_factory=list)
    zones: list = field(default_factory=list)
    remote: bool = False              # another component's walk (B.7): fitted whatever the read's reach
    dup_spans: list = field(default_factory=list)   # (junction id, form start, form end) of every DUP piece (round 28, 5c)

    def map_ref(self, p: int) -> Optional[int]:
        """Form coordinate of reference position p (0-based; a junction between p - 1 and p), None when p lies
        inside a piece or outside the form."""
        if p < self.ref_lo or p > self.ref_hi:
            return None
        idx = p - self.ref_lo
        for s, e, allele, _row in self.pieces:
            if e <= p:
                idx += len(allele) - (e - s)
            elif s < p:
                return None
            else:
                break
        return idx

    def map_span(self, a: int, b: int) -> list:
        """The form intervals holding reference [a, b] (0-based, closed): the reference stretches inside it and
        every piece whose interval touches it, whole."""
        out = []
        for rs, re_, fs, fe, is_piece in self.segments:
            if is_piece:
                if rs <= b and re_ >= a:
                    out.append((fs, fe))
            else:
                lo, hi = max(a, rs), min(b + 1, re_)
                if hi > lo:
                    out.append((fs + lo - rs, fs + hi - rs))
        return out


def set_zones(form: Form, spans: list) -> Form:
    """The form's zones: its marks and every event span of the component, each widened by MARGIN."""
    zones = [(m - MARGIN, m + MARGIN) for ms in form.marks.values() for m in ms]
    for a, b in spans:
        zones += [(lo - MARGIN, hi + MARGIN) for lo, hi in form.map_span(a, b)]
    zones.sort()
    merged: list = []
    for lo, hi in zones:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    form.zones = merged
    return form


@dataclass
class Cand:
    label: str
    rows: tuple                       # rows whose operations the walk holds (() for the reference)
    forms: list
    n_ops: int = 0
    ref: bool = False
    dup_rows: tuple = ()              # rows whose own walk is the same string (two records of one event)
    junctions: list = field(default_factory=list)   # the REQUIRED junction ids, each needing min_support reads
    kind: str = "row"                 # ref | row | pair | group | demoted | remote | foreign
    of: Optional[str] = None          # a demoted walk: the label of the walk it was cut from
    side: Optional[str] = None        # a demoted walk: the host side of its junction
    note: str = ""
    net: int = 0                      # its rows that are NET insertion rows (M213); such a walk yields to the same string of other rows (M215)

    @property
    def weight(self) -> float:
        return 0.0 if self.ref else 1.0 + 0.001 * self.n_ops


def _fetch(fa, contig: str, a: int, b: int, clen: int) -> str:
    a, b = max(a, 0), min(b, clen)
    return fa.fetch(contig, a, b).upper() if b > a else ""


def _piece_marks(row, t: str, n: int, allele: str) -> dict:
    """The junction ids of a piece placed at form position n: a deletion one id at the join, a duplication one id
    at the tandem junction (the middle of the doubled unit), everything else (row, 0) at the piece's start and
    (row, 1) at its end."""
    if not allele:
        return {(row, 0): [n]}
    if t == "DUP":
        return {(row, 0): [n + len(allele) // 2]}
    return {(row, 0): [n], (row, 1): [n + len(allele)]}


def compose(fa, contig: str, clen: int, pieces: list, F: int, junctions: dict, row_type: dict,
            inverted: bool = False, tail: Optional[tuple] = None) -> Optional[Form]:
    """left flank (F bases) + piece + reference between + ... + right flank (F bases). Marks: for a row whose
    piece is in the form the ids of its piece (`_piece_marks`); for every other junction of `junctions`
    ({id: [reference positions]}) its positions mapped into the form when inside it. `tail` = (side, id, refpos,
    seq) makes the form one-sided: an R tail replaces the right flank after refpos (a one-sided row whose host is
    on its left, compounded with event pieces to its left), an L tail the left flank before refpos (a one-sided
    row whose host is on its right, compounded with pieces to its right)."""
    pieces = sorted(pieces, key=lambda p: (p[0], p[1]))
    for (_, e1, _, _), (s2, _, _, _) in zip(pieces, pieces[1:]):
        if e1 > s2:
            return None
    cs0, ce_last = pieces[0][0], pieces[-1][1]
    side = tail[0] if tail else None
    if side == "L":
        lo = tail[2]
        if lo > cs0:
            return None
        parts, segs, cur, n = [tail[3].upper()], [], lo, len(tail[3])
        marks: dict = {tail[1]: [n]}
        os_mark = n
    else:
        lo = max(cs0 - F, 0)
        parts, segs, cur, n = [_fetch(fa, contig, lo, cs0, clen)], [(lo, cs0, 0, cs0 - lo, False)], cs0, cs0 - lo
        marks = {}
        os_mark = None
    dup_spans = []
    for s, e, allele, row in pieces:
        if s > cur:
            parts.append(_fetch(fa, contig, cur, s, clen)); segs.append((cur, s, n, n + s - cur, False)); n += s - cur
        for jid, ms in _piece_marks(row, row_type.get(row, ""), n, allele).items():
            marks.setdefault(jid, []).extend(ms)
        if row_type.get(row, "") == "DUP" and allele:
            dup_spans.append(((row, 0), n, n + len(allele)))
        parts.append(allele); segs.append((s, e, n, n + len(allele), True)); n += len(allele)
        cur = e
    if side == "R":
        hi = tail[2]
        if hi < ce_last:
            return None
        parts.append(_fetch(fa, contig, ce_last, hi, clen)); segs.append((ce_last, hi, n, n + hi - ce_last, False)); n += hi - ce_last
        marks.setdefault(tail[1], []).append(n)
        os_mark = n
        parts.append(tail[3].upper())
    else:
        hi = min(ce_last + F, clen)
        parts.append(_fetch(fa, contig, ce_last, hi, clen)); segs.append((ce_last, hi, n, n + hi - ce_last, False))
    form = Form(seq="".join(parts), ref_lo=lo, ref_hi=hi, pieces=list(pieces), marks={}, inverted=inverted,
                segments=segs, one_sided=side, one_sided_ref=tail[2] if tail else None, one_sided_mark=os_mark,
                dup_spans=dup_spans)
    for jid, js in junctions.items():
        if jid in marks:
            continue
        mapped = [q for q in (form.map_ref(p) for p in js) if q is not None]
        if mapped:
            marks[jid] = mapped
    form.marks = {r: sorted(set(v)) for r, v in marks.items()}
    return form


def ref_form(fa, contig: str, clen: int, lo: int, hi: int, junctions: dict) -> Form:
    """The reference over [lo, hi) with every junction marked."""
    lo, hi = max(lo, 0), min(hi, clen)
    form = Form(seq=_fetch(fa, contig, lo, hi, clen), ref_lo=lo, ref_hi=hi, pieces=[], marks={},
                segments=[(lo, hi, 0, hi - lo, False)])
    for jid, js in junctions.items():
        mapped = [q for q in (form.map_ref(p) for p in js) if q is not None]
        if mapped:
            form.marks[jid] = sorted(set(mapped))
    return form


def junction_forms(fa, contig: str, clen: int, piece, F: int, junctions: dict, inverted: bool) -> list:
    """An allele longer than two flanks is tested one junction at a time: left flank + its first F bases ((row, 0)),
    and its last F bases + right flank ((row, 1)); each a form whose far side is unknown to the reads."""
    s, e, allele, row = piece
    lo = max(s - F, 0)
    left = Form(seq=_fetch(fa, contig, lo, s, clen) + allele[:F], ref_lo=lo, ref_hi=s, pieces=[(s, e, allele, row)],
                marks={(row, 0): [s - lo]}, inverted=inverted,
                segments=[(lo, s, 0, s - lo, False), (s, e, s - lo, s - lo + len(allele[:F]), True)])
    nR = len(allele[-F:])
    right = Form(seq=allele[-F:] + _fetch(fa, contig, e, e + F, clen), ref_lo=e, ref_hi=min(e + F, clen),
                 pieces=[(s, e, allele, row)], marks={(row, 1): [nR]}, inverted=inverted,
                 segments=[(s, e, 0, nR, True), (e, min(e + F, clen), nR, nR + min(e + F, clen) - e, False)])
    for jid, js in junctions.items():
        if jid[0] == row:
            continue
        ml = [p - lo for p in js if lo <= p <= s]
        mr = [nR + (p - e) for p in js if e <= p <= e + F]
        if ml:
            left.marks[jid] = sorted(set(ml))
        if mr:
            right.marks[jid] = sorted(set(mr))
    return [left, right]


def one_sided_forms(fa, contig: str, clen: int, t: str, s: int, e: int, F: int, tails: dict, row, junctions: dict) -> list:
    """A row without a full allele: left flank + its R tail (one_sided R, junction (row, 0)), its L tail + right
    flank (one_sided L, junction (row, 1) for a pair, (row, 0) for a clip row). Coordinates: the R tail follows
    the junction at s (pairs / CLIP_R_ONLY: after the last aligned base) or s - 1 (REP_PAIR: before the first
    replaced base); the L tail precedes the first host base e (pairs) or s - 1 (CLIP_L_ONLY)."""
    tr, tl = tails.get("R"), tails.get("L")
    if t == "CLIP_L_ONLY":
        tr = None
    if t == "CLIP_R_ONLY":
        tl = None
    out = []
    if tr and len(tr) >= MIN_TAIL:
        jr = s - 1 if t == "REP_PAIR" else s
        lo = max(jr - F, 0)
        f = Form(seq=_fetch(fa, contig, lo, jr, clen) + tr.upper(), ref_lo=lo, ref_hi=jr, pieces=[],
                 marks={(row, 0): [jr - lo]}, one_sided="R", one_sided_ref=jr, one_sided_mark=jr - lo,
                 segments=[(lo, jr, 0, jr - lo, False)])
        for jid, js in junctions.items():
            if jid[0] != row:
                m = [p - lo for p in js if lo <= p <= jr]
                if m:
                    f.marks[jid] = sorted(set(m))
        out.append(f)
    if tl and len(tl) >= MIN_TAIL:
        jl = s - 1 if t == "CLIP_L_ONLY" else e
        jid_l = (row, 0) if t == "CLIP_L_ONLY" else (row, 1)
        hi = min(jl + F, clen)
        f = Form(seq=tl.upper() + _fetch(fa, contig, jl, hi, clen), ref_lo=jl, ref_hi=hi, pieces=[],
                 marks={jid_l: [len(tl)]}, one_sided="L", one_sided_ref=jl, one_sided_mark=len(tl),
                 segments=[(jl, hi, len(tl), len(tl) + hi - jl, False)])
        for jid, js in junctions.items():
            if jid[0] != row:
                m = [len(tl) + (p - jl) for p in js if jl <= p <= hi]
                if m:
                    f.marks[jid] = sorted(set(m))
        out.append(f)
    return out


def demoted_form(form: Form, jid, F: int, side: Optional[str] = None) -> Optional[Form]:
    """The one-sided walk a complete walk keeps at ONE of its junctions when the other junction has no reads: the
    reference up to the junction plus the walk's own sequence beyond it up to F bases, cut at the walk's next
    junction of the same row (an insertion's allele, an inverted segment's first F bases, never the host beyond
    the allele, which no read reached). The host side is the junction's own (k = 0: host on the left, an R tail;
    k = 1: host on the right, an L tail) unless `side` names it (a mixed row's one-sided form at its unique
    junction, round 28 6a). Returns None when the known tail is shorter than MIN_TAIL."""
    row, k = jid
    ms = form.marks.get(jid)
    if not ms or form.one_sided:
        return None
    m = ms[0]
    other = form.marks.get((row, 1 - k), [])
    side = side or ("R" if k == 0 else "L")
    if side == "R":                                    # host on the left: the R tail begins at the mark
        cut = min([m + F] + [x for x in other if x > m])
        tail = form.seq[m:cut]
        if len(tail) < MIN_TAIL:
            return None
        lo = max(m - F, 0)
        rp = _ref_at(form, m, "R")
        if rp is None:
            return None
        f = Form(seq=form.seq[lo:m] + tail, ref_lo=rp - (m - lo), ref_hi=rp, pieces=[], marks={jid: [m - lo]},
                 one_sided="R", inverted=form.inverted, one_sided_ref=rp, one_sided_mark=m - lo,
                 segments=[(rp - (m - lo), rp, 0, m - lo, False)])
    else:                                              # host on the right: the L tail ends at the mark
        cut = max([m - F] + [x for x in other if x < m])
        cut = max(cut, 0)
        tail = form.seq[cut:m]
        if len(tail) < MIN_TAIL:
            return None
        hi = min(m + F, len(form.seq))
        rp = _ref_at(form, m, "L")
        if rp is None:
            return None
        f = Form(seq=tail + form.seq[m:hi], ref_lo=rp, ref_hi=rp + (hi - m), pieces=[], marks={jid: [len(tail)]},
                 one_sided="L", inverted=form.inverted, one_sided_ref=rp, one_sided_mark=len(tail),
                 segments=[(rp, rp + (hi - m), len(tail), len(tail) + hi - m, False)])
    return f


def _ref_at(form: Form, m: int, side: str) -> Optional[int]:
    """The reference position of form position m, read from the reference segment on the host side of m (R: the
    segment ending at m, L: the segment beginning at m)."""
    for rs, re_, fs, fe, is_piece in form.segments:
        if is_piece or fs >= fe:
            continue
        if side == "R" and fs < m <= fe:
            return rs + (m - fs)
        if side == "L" and fs <= m < fe:
            return rs + (m - fs)
    return None


# -------------------------------------------------------------------------------------------------- components
def _reach(bam_path: str, sample: int = 2000) -> int:
    """How far a read can carry information: the 99th percentile read length of the BAM's primaries (sampled)."""
    bam = pysam.AlignmentFile(bam_path, "rb")
    lens = []
    for a in bam.fetch(until_eof=True):
        if a.is_secondary or a.is_supplementary or a.is_unmapped or a.query_length == 0:
            continue
        lens.append(a.query_length)
        if len(lens) >= sample:
            break
    bam.close()
    if not lens:
        return 10000
    lens.sort()
    return int(lens[min(len(lens) - 1, int(0.99 * len(lens)))])


def _eligible(df: pd.DataFrame) -> list:
    rows = []
    for i in df.index:
        t = str(df.at[i, "type"])
        if t not in EVENT_TYPES + PAIR_TYPES + CLIP_TYPES + (FOREIGN,):
            continue
        if "refine_status" in df.columns:
            rs = str(df.at[i, "refine_status"])
            if rs == MIXED and t not in MIXED_DEFERRED:
                continue
            if rs in NO_OWN_WALK and (t not in EVENT_TYPES or t in ("INV", "DUP")):
                continue                            # a repeat row joins compounds through its piece: DEL / INS / REP only
        if "edge" in df.columns and pd.notna(df.at[i, "edge"]) and int(df.at[i, "edge"]) != 0:
            continue
        rows.append(i)
    return rows


def components(df: pd.DataFrame, rows: list, reach: int, max_rows: int = MAX_ROWS) -> list:
    """Rows of one contig grouped by read reach: two rows are linked when a junction of one lies within `reach`
    of a junction of the other (a read could carry both). Components wider than max_rows are cut at their widest
    gaps (a row then loses the neighbours on the far side of a cut; graph_note says so)."""
    by_contig: dict = {}
    for i in rows:
        by_contig.setdefault(str(df.at[i, "contig"]), []).append(i)
    out = []
    for contig, idx in by_contig.items():
        js = {i: _row_span(df, i) for i in idx}
        idx = [i for i in idx if js[i] is not None]
        order = sorted(idx, key=lambda i: min(js[i]))
        comp, last_hi = [], None
        for i in order:
            lo, hi = min(js[i]), max(js[i])
            if comp and lo - last_hi > reach:
                out.extend(_cut(comp, js, max_rows))
                comp, last_hi = [], None
            comp.append(i)
            last_hi = hi if last_hi is None else max(last_hi, hi)
        if comp:
            out.extend(_cut(comp, js, max_rows))
    return out


def _cut(comp: list, js: dict, max_rows: int) -> list:
    """A component wider than max_rows is split at its widest gap, and each piece again until every piece holds
    at most max_rows rows (the first version cut (n - 1) // max_rows times at the widest gaps of the whole
    component, which left pieces of 49 and 59 rows: hostblock s2 / s3, where the selection then ran for hours)."""
    if len(comp) <= max_rows:
        return [(comp, False)]
    comp = sorted(comp, key=lambda i: min(js[i]))
    k = max(range(len(comp) - 1), key=lambda k: min(js[comp[k + 1]]) - max(js[comp[k]]))
    out = []
    for piece in (comp[:k + 1], comp[k + 1:]):
        out.extend((p, True) for p, _ in _cut(piece, js, max_rows))
    return out


# --------------------------------------------------------------------------------------------------- candidates
def _mixed_side(df: pd.DataFrame, i) -> Optional[str]:
    """The unique junction of a `mixed` row (refine_row's `mixed_side`, R or L), None for every other row."""
    if "refine_status" not in df.columns or str(df.at[i, "refine_status"]) != MIXED or "mixed_side" not in df.columns:
        return None
    v = df.at[i, "mixed_side"]
    return v if isinstance(v, str) and v in ("R", "L") else None


def pre_status_of(df: pd.DataFrame, i) -> str:
    return str(df.at[i, "refine_status"]) if "refine_status" in df.columns else ""


def _no_own_walk(df: pd.DataFrame, i) -> bool:
    """A `repeat` row: both junctions placed inside repeat copies by refine; its operation joins compounds only (6b)."""
    return pre_status_of(df, i) in NO_OWN_WALK


def _no_walk_verdict(df: pd.DataFrame, i, why: str) -> tuple:
    """The verdict of a row no walk explains: unsupported for a row with a walk of its own, untested (refine's verdict
    stands) for a `repeat` row, which had none to lose."""
    if _no_own_walk(df, i):
        return "untested", "repeat row: no walk of its own; " + why
    return "unsupported", why


def _read_names(df: pd.DataFrame, i) -> set:
    v = df.at[i, "reads"] if "reads" in df.columns else None
    return {n for n in str(v).split(",") if n} if isinstance(v, str) and v and v != "nan" else set()


def carried_sets(df: pd.DataFrame, rows: list, bam, contig: str, clen: int) -> dict:
    """The sets of operations (>= 2 rows) a read carries in ONE primary alignment: a read's path through the
    site, the read-threading that names the compound walks (refine._carries_row's test: every operation of the row
    present within 50 bp at its size). {sorted tuple of rows: number of reads}. Only rows written as CIGAR
    operations can be carried this way; split-read rows join compounds through shared read lists instead."""
    from .refine import _carries_row, _spans_row
    if not rows:
        return {}
    lo = min(int(df.at[i, "start"]) for i in rows) - 1
    hi = max(int(df.at[i, "end"]) for i in rows)
    sets: dict = {}
    seen = set()
    for a in bam.fetch(contig, max(lo - 200, 0), min(hi + 200, clen)):
        if a.is_unmapped or a.is_secondary or a.is_supplementary or a.cigartuples is None or a.query_name in seen:
            continue
        seen.add(a.query_name)
        held = tuple(sorted(j for j in rows if _spans_row(a, df, j) and _carries_row(a, df, j)))
        if len(held) >= 2:
            sets[held] = sets.get(held, 0) + 1
    return sets


def _junction_ids_of_rows(df: pd.DataFrame, rows) -> list:
    out = []
    for r in rows:
        for jid, _, _ in _ids_of(df, r):
            if jid not in out:
                out.append(jid)
    return out


def linked_inversions(df: pd.DataFrame, comp: list, fa, contig: str, clen: int, F: int, junctions: dict,
                      row_type: dict, sided: dict) -> list:
    """An inversion longer than the reads is two one-sided rows: one at each junction, each naming the other end of
    the segment on the minus strand as its far anchor (translocation.link_walks joins them after this graph). Both are
    junctions of ONE molecule, not two competing walks: a read crossing both (the segment shorter than the read) is
    evidence for both. As two separate one-sided walks it counted for one only (each read's best walk, exclusive),
    and the other junction, with min_support reads of its own on the reads, fell below it and the inversion was lost
    (grid v4 main_af0.3_d10_s2 1107737-1115736, 2026-10-07: junction B's 2 reads, one also crossing A, gave the B
    walk 1 exclusive read; B 141912e had reported the inversion). Every pair of one-sided rows whose adjacencies bound
    one segment in place (`translocation._links` INV) is also ONE walk of the inverted allele with both rows' junctions
    required (n_ops 1, kind "linked"). It is a candidate like any other (D7 review, 2026-10-08): it joins two rows, so
    the compound-evidence rule applies, its evidence being min_support reads that cross BOTH its junctions and fit it
    better than either row's walk (two BNDs of different molecules in inversion geometry would otherwise pool their
    support into one inversion); it is demoted at a junction without min_support crossing fits and collapsed with
    another spelling of the same allele like any walk. Only geometry the linker would join is proposed; the reads
    decide."""
    from .translocation import _adjacency, _links, TOL
    if "path" not in df.columns:
        return []                                   # a table without described walks names no far anchor
    rows = [i for i in comp if row_type[i] in CLIP_TYPES and any(k[0] == i for k in sided)]
    adj = {}
    for i in rows:
        a = _adjacency(df, i, lambda i_, s_: "", lambda i_: None, need_material=False)
        if a is not None:
            adj[i] = a
    out, seen = [], set()
    for i in adj:
        for k in adj:
            if i == k:
                continue
            g = _links(adj[i], adj[k], TOL)
            if g is None or g[0] != "INV":
                continue
            s, e = int(g[1]), int(g[2])
            ia, ib = (i, k) if all(b[1] == "L" for b in adj[i].be) else (k, i)    # junction A: both breakends 'L'
            if (ia, ib) in seen:
                continue
            seen.add((ia, ib))
            allele = _fetch(fa, contig, s - 1, e, clen).translate(RC)[::-1]
            piece = (s - 1, e, allele, ia)
            if len(allele) > 2 * F:
                forms = junction_forms(fa, contig, clen, piece, F, junctions, True)
            else:
                f = compose(fa, contig, clen, [piece], F, junctions, {ia: "INV"}, inverted=True)
                forms = [f] if f is not None else []
            # junction A is the piece's start, junction B its end: each row's junction is marked there and only
            # there (a row's reference position cannot place it: a view of junction A from inside the segment
            # sits at the segment's far end, which is junction B's position on the reference)
            jb = (ib, 0)
            for f in forms:
                f.marks.pop(jb, None)
                if (ia, 1) in f.marks:
                    f.marks[jb] = f.marks.pop((ia, 1))
            if not forms or not any((ia, 0) in f.marks for f in forms) or not any(jb in f.marks for f in forms):
                continue
            out.append(Cand(f"row{ia}~row{ib}", (ia, ib), forms, n_ops=1, kind="linked", junctions=[(ia, 0), jb],
                            note=f"inversion {s}-{e} linked from its two junctions"))
    return out


def build_candidates(df: pd.DataFrame, comp: list, fa, contig: str, clen: int, F: int, ins_of, tails_of,
                     min_support: int, bam=None) -> tuple[list, dict, list]:
    """Every walk of a component: the reference (one form per junction cluster), each row's own walk (full
    allele; junction forms for an allele longer than 2F; one-sided forms from the known tails), two-row walks
    for rows within reach that share a read or a HAP group, a one-sided walk compounded with an event row on its
    host side (a read clipped at the one-sided junction that carries the neighbouring operation too fits neither
    alone), and the HAP / shared-read groups as one walk each. Identical strings of different rows collapse into
    one candidate (`dup_rows`). Returns (candidates, {row: reason} for rows with no walk, junction clusters)."""
    junctions = _junction_map(df, comp)
    row_type = {i: str(df.at[i, "type"]) for i in comp}
    row_j = {i: sorted({p for _, p, _ in _ids_of(df, i)}) for i in comp}
    # reference forms: one per cluster of junctions closer than 2F
    pts = sorted((p, i) for i, v in row_j.items() for p in v)
    clusters, cur = [], [pts[0][0], pts[0][0]]
    for p, _ in pts[1:]:
        if p - cur[1] > 2 * F:
            clusters.append(tuple(cur)); cur = [p, p]
        else:
            cur[1] = p
    clusters.append(tuple(cur))
    ref = Cand("ref", (), [ref_form(fa, contig, clen, lo - F, hi + F, junctions) for lo, hi in clusters], ref=True, kind="ref")
    cands, untested, pieces, sided, no_own = [ref], {}, {}, {}, set()
    net_rows: set = set()             # M215: INS rows whose piece is the molecule between the anchors (refine._net_molecule)
    for i in comp:
        t = row_type[i]
        s, e = int(df.at[i, "start"]), int(df.at[i, "end"])
        if t == FOREIGN:
            # a molecule anchored in host at neither end (big-events, finddel/molecules.py): its walk takes the reads
            # it explains and is never a record; its own sequence, marked at its departures, fitted at any reach
            seq = ins_of(i)
            deps = foreign_departures(df.at[i, "path"], contig) if "path" in df.columns else []
            if not seq or not deps:
                untested[i] = "foreign walk without a sequence"
                continue
            marks = {(i, k): [n] for k, (n, _) in enumerate(deps)}
            ps = [p for _, p in deps if p is not None]
            f = Form(seq=seq.upper(), ref_lo=min(ps), ref_hi=max(ps), pieces=[], marks=marks, remote=True)
            cands.append(Cand(f"foreign{i}", (i,), [f], n_ops=1, kind="foreign", junctions=list(marks)))
            continue
        inv = t in ("INV", "INV_JUNCTION")
        piece = _event_piece(fa, contig, df, i, ins_of) if t in EVENT_TYPES else None
        if piece is not None:
            ps, pe, allele = piece
            if t == "INS" and pe > ps:
                net_rows.add(i)           # a plain insertion's piece is an empty interval
            if allele and allele == _fetch(fa, contig, ps, pe, clen):
                untested[i] = "allele identical to the reference"
                continue
            pieces[i] = (ps, pe, allele, i)
            if _no_own_walk(df, i):
                # a `repeat` row (round 28, 6b): refine placed both its junctions inside repeat copies, so the row's own
                # walk is no candidate (the junctions carry no position of their own); its piece still joins the
                # compound walks with a neighbour whose junction IS placed, where the reads carrying both operations
                # are the evidence (M137's inner junction: an inverted reinsertion 84 bp past a deletion)
                no_own.add(i)
                continue
            if len(allele) > 2 * F:
                forms = junction_forms(fa, contig, clen, (ps, pe, allele, i), F, junctions, inv)
            else:
                f = compose(fa, contig, clen, [(ps, pe, allele, i)], F, junctions, row_type, inverted=inv)
                forms = [f] if f is not None else []
            if not forms:
                untested[i] = "own allele not composable"
                continue
            cands.append(Cand(f"row{i}", (i,), forms, n_ops=1, junctions=_junction_ids_of_rows(df, (i,))))
            # a `mixed` INS / REP row (round 28, 6a): its one-sided form at the UNIQUE junction is a candidate too,
            # built as the demotion path builds it (the walk's own sequence beyond the junction); the two-sided walk
            # stays a candidate only where a read fits it strictly better than this form (decide_component)
            side = _mixed_side(df, i)
            if side and allele:
                jid = (i, 0) if side == "R" else (i, 1)
                form = next((f for f in forms if jid in f.marks), None)
                f1 = demoted_form(form, jid, F, side=side) if form is not None else None
                if f1 is not None:
                    note = str(df.at[i, "refine_note"]) if "refine_note" in df.columns else ""
                    cands.append(Cand(f"row{i}>{side}", (i,), [f1], n_ops=1, kind="demoted", of=f"row{i}", side=side,
                                      junctions=[jid], note="mixed anchor (" + (note.split(", junction")[0] if note else
                                                                                 "the other junction lies in a repeat") + ")"))
                    sided[(i, side)] = f1
        else:
            if t in EVENT_TYPES:
                untested[i] = "insert not resolvable" if t in ("INS", "REP") else f"no haplotype for {t}"
                continue
            forms = one_sided_forms(fa, contig, clen, t, s, e, F, tails_of(i), i, junctions)
            if not forms:
                untested[i] = f"no tail >= {MIN_TAIL} bp"
                continue
            have = [jid for f in forms for jid in f.marks if jid[0] == i]
            cands.append(Cand(f"row{i}", (i,), forms, n_ops=1, junctions=have))
            for f in forms:
                sided[(i, f.one_sided)] = f
    cands += linked_inversions(df, comp, fa, contig, clen, F, junctions, row_type, sided)
    # compound walks: pairs of rows within reach whose read lists share a read or that M78 grouped, then the groups
    short = [i for i in pieces if len(pieces[i][2]) <= 2 * F]      # DUP included: H5 = a duplication + a novel part
    reads_of = {i: _read_names(df, i) for i in short}
    grp = {}
    if HAP_GROUP in df.columns:
        for i in short:
            g = df.at[i, HAP_GROUP]
            if isinstance(g, str) and g:
                grp.setdefault(g, []).append(i)
    pairs = []
    for x in range(len(short)):
        for y in range(x + 1, len(short)):
            i, j = short[x], short[y]
            (s1, e1, _, _), (s2, e2, _, _) = pieces[i], pieces[j]
            if s1 > s2:
                (s1, e1), (s2, e2) = (s2, e2), (s1, e1)
            if e1 > s2 or s2 - e1 > 2 * F:
                continue                            # overlapping = alleles of one site; farther than two flanks = no read holds both
            if i in no_own and j in no_own:
                continue                            # two repeat rows: no member whose junctions are placed (6b)
            shared = len(reads_of[i] & reads_of[j])
            same_group = any(i in m and j in m for m in grp.values())
            sup = float(df.at[i, "support"] or 0) + float(df.at[j, "support"] or 0)
            # every pair a read could span is a candidate, shared reads or not: the aligner may write a read of
            # two operations in neither row's words (near s3 278280: an IS moved by 59 bp = INS 1030 + DEL 1029,
            # its carriers written as D58 + I58, in no row's read list and carrying no row's operation at its
            # size), and the first version, which asked for a shared read or an M78 group, never proposed the
            # compound walk, so the 58 bp artefact row kept three exclusive reads. Ranked by shared reads, then
            # by the gap between the rows (the nearest pairs first), capped at MAX_PAIRS.
            pairs.append((shared + (min_support if same_group else 0), -(s2 - e1), sup, i, j))
    # a one-sided walk compounded with an event row on its host side: the R tail of row i after the pieces of row
    # j to its left, the L tail of row i before the pieces of row j to its right
    for (i, side), f in sided.items():
        jr = f.one_sided_ref
        for j in short:
            s2, e2, _, _ = pieces[j]
            if i in no_own and j in no_own:
                continue
            if side == "R" and (e2 > jr or jr - e2 > 2 * F):
                continue
            if side == "L" and (s2 < jr or s2 - jr > 2 * F):
                continue
            shared = len(_read_names(df, i) & reads_of[j])
            gap = (jr - e2) if side == "R" else (s2 - jr)
            pairs.append((shared, -gap, float(df.at[j, "support"] or 0), j, (i, side)))
    pairs.sort(key=lambda p: (-p[0], -p[1], -p[2]))
    # a long allele's junction form joins a compound with a short piece within reach of THAT junction (round 28, 6c,
    # M136: a 20 kb insertion 590 bp from an IS insertion of the same cell - the reads crossing the insertion's left
    # junction carry the IS too, fit no candidate, and the junction died). The compound holds the long walk's two
    # junction forms, the near one extended by the neighbour's piece (its tail = the allele's first / last F bases),
    # so every junction of both rows is required; the gap is measured from the junction, not from the whole allele.
    long_pairs = []
    for i in pieces:
        s1, e1, allele_i, _ = pieces[i]
        if len(allele_i) <= 2 * F or i in no_own:
            continue
        for j in short:
            s2, e2, _, _ = pieces[j]
            shared = len(_read_names(df, i) & reads_of[j])
            if e2 <= s1 and s1 - e2 <= 2 * F:
                long_pairs.append((shared, -(s1 - e2), i, j, "R"))
            elif s2 >= e1 and s2 - e1 <= 2 * F:
                long_pairs.append((shared, -(s2 - e1), i, j, "L"))
    long_pairs.sort(key=lambda p: (-p[0], -p[1]))
    for _, _, i, j, side in long_pairs[:MAX_PAIRS]:
        s1, e1, allele_i, _ = pieces[i]
        inv_i = row_type[i] in ("INV", "INV_JUNCTION")
        jf = junction_forms(fa, contig, clen, pieces[i], F, junctions, inv_i)
        inv = inv_i or row_type[j] in ("INV", "INV_JUNCTION")
        if side == "R":
            f = compose(fa, contig, clen, [pieces[j]], F, junctions, row_type, inverted=inv, tail=("R", (i, 0), s1, allele_i[:F]))
            forms, rows, drop = ([f, jf[1]], (j, i), (i, 1)) if f is not None else (None, None, None)
        else:
            f = compose(fa, contig, clen, [pieces[j]], F, junctions, row_type, inverted=inv, tail=("L", (i, 1), e1, allele_i[-F:]))
            forms, rows, drop = ([jf[0], f], (i, j), (i, 0)) if f is not None else (None, None, None)
        if forms is None:
            continue
        f.marks.pop(drop, None)          # the allele's far junction is not at this end of it: the other form holds it
        # the tail is the allele's KNOWN first / last F bases, so the near form is a junction form of a full allele
        # (junction_forms' kind: two-sided, its far side unknown to the reads), not a one-sided walk: a one-sided form
        # is fitted only with alignments clipped (or writing an insertion) at its junction, which refused every read
        # that crosses the neighbour's junctions but ends before the long allele's (the neighbour's own carriers), and
        # the solver added the neighbour's demoted form beside the compound to explain them
        f.one_sided = f.one_sided_ref = f.one_sided_mark = None
        cands.append(Cand("+".join(f"row{r}" for r in rows), rows, forms, n_ops=2, kind="pair",
                          junctions=_junction_ids_of_rows(df, rows)))
    # groups: M78's and chains of pairs sharing >= min_support reads
    par = {i: i for i in short}

    def f_(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for shared, _, _, i, j in pairs:
        if shared >= min_support and not isinstance(j, tuple):
            par[f_(i)] = f_(j)
    groups: dict = {}
    for i in short:
        groups.setdefault(f_(i), []).append(i)
    group_sets = [sorted(m) for m in groups.values() if len(m) >= 3] + [sorted(m) for m in grp.values() if len(m) >= 3]
    seen = set()
    for shared, _, _, i, j in pairs[:MAX_PAIRS]:
        if isinstance(j, tuple):
            k, side = j
            fo = sided[(k, side)]
            jid = next(jid for jid in fo.marks if jid[0] == k)
            tail = fo.seq[fo.one_sided_mark:] if side == "R" else fo.seq[:fo.one_sided_mark]
            f = compose(fa, contig, clen, [pieces[i]], F, junctions, row_type,
                        inverted=row_type[i] in ("INV", "INV_JUNCTION") or fo.inverted,
                        tail=(side, jid, fo.one_sided_ref, tail))
            if f is not None:
                lab = f"row{i}+row{k}" if side == "R" else f"row{k}+row{i}"
                cands.append(Cand(lab, (i, k), [f], n_ops=2, kind="pair",
                                  junctions=_junction_ids_of_rows(df, (i,)) + [jid]))
            continue
        f = compose(fa, contig, clen, [pieces[i], pieces[j]], F, junctions, row_type,
                    inverted=any(row_type[k] in ("INV", "INV_JUNCTION") for k in (i, j)))
        if f is not None:
            cands.append(Cand(f"row{i}+row{j}", (i, j), [f], n_ops=2, kind="pair",
                              junctions=_junction_ids_of_rows(df, (i, j)))); seen.add((i, j))
    # the reads' own paths: every set of operations some read carries in one alignment is a walk (M78's 258_L:
    # the 8.7 kb read carries four deletions, the 4.1 kb read three of them - two different walks)
    if bam is not None:
        held = carried_sets(df, [i for i in short if row_type[i] in DEL_TYPES + ("INS", "REP")], bam, contig, clen)
        group_sets += [list(k) for k, n in sorted(held.items(), key=lambda kv: -kv[1])[:MAX_PAIRS]]
    for members in group_sets:
        key = tuple(members)
        if key in seen or len(members) > MAX_GROUP or all(m in no_own for m in members):
            continue
        seen.add(key)
        f = compose(fa, contig, clen, [pieces[m] for m in members], F, junctions, row_type,
                    inverted=any(row_type[k] in ("INV", "INV_JUNCTION") for k in members))
        if f is not None:
            cands.append(Cand("+".join(f"row{m}" for m in members), key, [f], n_ops=len(members), kind="group",
                              junctions=_junction_ids_of_rows(df, members)))
    for c in cands:
        c.net = sum(1 for r in c.rows if r in net_rows)
    # identical strings are one walk: two records of one event (the rows tie by construction, M66's duplicates);
    # the walk with fewer net insertion rows stands for the string (M215, `collapse_walks`)
    by_seq: dict = {}
    out = []
    for c in cands:
        if c.ref or len(c.forms) != 1 or c.kind == "foreign":
            out.append(c); continue
        k = c.forms[0].seq
        if k in by_seq:
            d = by_seq[k]
            if c.net < d.net:
                out[next(x for x, o in enumerate(out) if o is d)] = c
                by_seq[k] = c
                c.dup_rows = tuple(sorted(set(c.dup_rows) | set(d.dup_rows)))
                c, d = d, c
            d.dup_rows = tuple(sorted(set(d.dup_rows) | set(c.rows)))
            for r, m in c.forms[0].marks.items():
                d.forms[0].marks[r] = sorted(set(d.forms[0].marks.get(r, [])) | set(m))
            d.label += "=" + c.label
        else:
            by_seq[k] = c; out.append(c)
    # every form's zones: the event spans of the whole component, so an indel run a read carries inside any
    # candidate's span is never excluded from a fit (B.6: H5's extra block copy, left-aligned by mappy 1.3 kb from
    # the mark, "fitted" the walks of the block's duplication and of the novel part alone)
    spans = [_event_span(row_type[i], int(df.at[i, "start"]), int(df.at[i, "end"])) for i in comp if row_type[i] != FOREIGN]
    for c in out:
        for f in c.forms:
            set_zones(f, spans)
    return out, untested, clusters


def demoted_candidates(cands: list, D: np.ndarray, XJ: list, rules: list, min_support: int, F: int, spans: list) -> list:
    """A.4: a row's complete walk with >= 2 required junctions, some with >= min_support crossing fits and some
    without, keeps a ONE-SIDED walk per supported junction (the reads prove that junction and the walk's own
    sequence beyond it, nothing more). Offered also when the walk STANDS on its fitting reads (a closed walk with
    2 + 1 crossing reads, R1): its exclusive reads can still fall short under a choice (the weak junction's single
    read tied with a second allele of the breakend, or taken by a better walk), and without the one-sided walk the
    row would leave no record where its strong junction is proven. The demoted walk holds the complete walk's
    junction id, so a read tied between the two counts for both (`evaluate_choice`) and the complete walk, which
    explains more, wins whenever it is feasible. A junction already held by a clip row of the component (its
    own R / L form at the same reference position) is not demoted again: that row is the record. Compound walks are
    not demoted (a compound with a failing junction is dead; its members are judged on their own). Returns the new
    candidates."""
    held = {(f.one_sided, f.one_sided_ref) for c in cands if (c.kind == "row" and len(c.junctions) == 1) or c.kind == "demoted"
            for f in c.forms if f.one_sided}
    fits_any = np.isfinite(D)
    out = []
    for ci, c in enumerate(cands):
        if c.ref or c.kind not in ("row", "linked") or len(c.junctions) < 2:
            continue
        M = fits_any[:, ci][:, None] & XJ[ci]
        per = dict(zip(c.junctions, (int(x) for x in M.sum(axis=0))))
        alive = [j for j in c.junctions if per[j] >= min_support]
        dead_j = [j for j in c.junctions if j not in alive]
        if not alive or not dead_j:
            continue
        closed = any(cl for _, cl in rules[ci].groups)
        note = "junction " + ",".join(f"{j[0]}:{j[1]}" for j in dead_j) + \
               f" has {min(per[j] for j in dead_j)} crossing reads " + \
               (f"(the walks met: {min_support} distinct exclusive reads over its junctions, one at each, are needed)"
                if closed else f"(< min_support {min_support})")
        for jid in alive:
            form = next((f for f in c.forms if jid in f.marks), None)
            if form is None:
                continue
            if form.one_sided:                       # a pair's own R / L form is already the one-sided walk
                f, side = form, form.one_sided
            else:
                f = demoted_form(form, jid, F)
                if f is None:
                    continue
                side = f.one_sided
            if (side, f.one_sided_ref) in held:
                continue
            held.add((side, f.one_sided_ref))
            set_zones(f, spans)
            out.append(Cand(f"{c.label}>{side}{jid[0]}", (jid[0],), [f], n_ops=1, kind="demoted", of=c.label,
                            side=side, junctions=[jid], note=note))
    return out


def collapse_walks(cands: list, D: np.ndarray, F: int) -> dict:
    """B.5: two complete single-form walks that are the SAME STRING within two reads' noise are one walk. The
    core of each (its form without the outer half flanks, so two spellings of one haplotype whose junctions sit
    at different phases of an array still meet) is aligned inside the other (edlib HW); both within
    `error_budget(the walks' allele length, ANALYSIS_BAR, reads=2)` = the same walk (circle s1 326222: two
    placements of one deletion one base apart inside an imperfect copy; the 1 bp-jitter double records of a
    deletion inside an array; one allele written twice from two carriers' errors). The reads' EDIT VOTE keeps
    one: the smaller summed edits over the reads fitting both (ties: a row's own walk over a compound, then the
    lower label); the loser's rows become the winner's duplicates and the loser leaves the search, so the
    solver never trades the two off by the unexplained-read term. Returns {loser column: winner column}."""
    single = [ci for ci, c in enumerate(cands) if not c.ref and c.kind in ("row", "pair", "group", "linked")
              and len(c.forms) == 1 and not c.forms[0].one_sided]
    alt_len = {ci: max([1] + [len(a) for _, _, a, _ in cands[ci].forms[0].pieces]) for ci in single}
    out: dict = {}
    for x in range(len(single)):
        a = single[x]
        if a in out:
            continue
        for y in range(x + 1, len(single)):
            b = single[y]
            if b in out:
                continue
            fa_, fb_ = cands[a].forms[0], cands[b].forms[0]
            k = int(error_budget(max(alt_len[a], alt_len[b]), ANALYSIS_BAR, reads=2))
            same_len = abs(len(fa_.seq) - len(fb_.seq)) <= k
            ra, rb = set(cands[a].rows), set(cands[b].rows)
            if not same_len and (cands[a].net or cands[b].net) and not (ra <= rb or rb <= ra):
                # M215: a net insertion row spans its outer anchors, the rows of its parts the span between the
                # parts, so the two forms of that one string differ in length by the reference between them; what
                # they share is the NET length change, and the cores below are compared inside the other form
                # whatever its window. Only for a pair with a net row, and never for a walk against a compound
                # holding all its rows: that compound is the walk plus another row of the table, and a budget that
                # grows with the longest allele would call a small second event beside a long insertion its noise
                # (HG002 chr22 23852614, run v4 of 9a19fa2: INS 24,269 = INS 24,269 + DEL 89 = INS 24,269 +
                # REP 754 / 527, 16 reads unexplained)
                same_len = abs((len(fa_.seq) - (fa_.ref_hi - fa_.ref_lo)) - (len(fb_.seq) - (fb_.ref_hi - fb_.ref_lo))) <= k
            if not same_len:
                continue
            if not (_core_inside(fb_.seq, fa_.seq, F, k) and _core_inside(fa_.seq, fb_.seq, F, k)):
                continue
            both = np.isfinite(D[:, a]) & np.isfinite(D[:, b])
            da, db = float(D[both, a].sum()), float(D[both, b].sum())
            rank = lambda ci: (0 if cands[ci].kind == "row" else 1, cands[ci].label)
            # M215: the walk with fewer net insertion rows stands for the string, before the edit vote (the net row
            # is the fallback description of an array's departures; where the rows of the parts, or a plain row,
            # spell the same string, they are the record)
            win, lose = (a, b) if (cands[a].net, da, rank(a)) <= (cands[b].net, db, rank(b)) else (b, a)
            w, l = cands[win], cands[lose]
            w.dup_rows = tuple(sorted((set(w.dup_rows) | set(l.rows) | set(l.dup_rows)) - set(w.rows)))
            w.label += "~" + l.label
            w.note = (w.note + "; " if w.note else "") + f"collapsed {l.label} (edits {da:.0f} vs {db:.0f})"
            out[lose] = win
            if lose == a:
                break
    return out


def _core_inside(q: str, t: str, F: int, k: int) -> bool:
    core = q[F // 2: len(q) - F // 2] if len(q) > F else q
    if not core:
        return False
    r = edlib.align(core, t, mode="HW", k=k)
    return r["editDistance"] >= 0


def build_allele_index(df: pd.DataFrame, rows: list, fa, bam, clen_of: dict, F: int, ins_of, tails_of) -> Optional[tuple]:
    """B.7: every eligible event row's own single-form walk (its composed form; junction forms of alleles longer
    than two flanks and one-sided walks are not indexed), written to a FASTA and indexed (mappy map-hifi, all
    chains, so a hit a longer hit would hide is reported too), so a one-sided walk of one component can
    find the walk of a row ANYWHERE in the table that already explains its reads (M77: a clip pile at a block's
    source copy whose reads are reads of a called insertion far away). Returns (aligner, {name: (row, Form)})."""
    import os
    import tempfile
    meta: dict = {}
    fd, path = tempfile.mkstemp(suffix=".fa", prefix="finddel_walks_")
    n = 0
    with os.fdopen(fd, "w") as fh:
        for i in rows:
            contig = str(df.at[i, "contig"])
            clen = clen_of.get(contig)
            if clen is None:
                continue
            t = str(df.at[i, "type"])
            if t not in EVENT_TYPES:
                continue                          # a one-sided walk elsewhere knows no more than the local one
            s, e = int(df.at[i, "start"]), int(df.at[i, "end"])
            piece = _event_piece(fa, contig, df, i, ins_of)
            if piece is None or len(piece[2]) > 2 * F:
                continue
            f = compose(fa, contig, clen, [(piece[0], piece[1], piece[2], i)], F, _junction_map(df, [i]), {i: t},
                        inverted=t in ("INV", "INV_JUNCTION"))
            if f is None:
                continue
            f.remote = True
            set_zones(f, [_event_span(t, s, e)])
            meta[f"row{i}"] = (i, f)
            fh.write(f">row{i}\n{f.seq}\n")
            n += 1
    if n == 0:
        os.unlink(path)
        return None
    import mappy
    from .refine import MM_F_ALL_CHAINS
    aligner = mappy.Aligner(path,
                            preset=platform.active().map_preset, n_threads=1, extra_flags=MM_F_ALL_CHAINS, best_n=1000)
    os.unlink(path)
    return aligner, meta


def remote_candidates(cands: list, comp: list, remote: Optional[tuple]) -> list:
    """B.7: a one-sided candidate's walk (flank + tail) mapped against the index of every row's walk; a hit on a
    row OUTSIDE this component whose matched stretch holds >= MIN_TAIL + MARGIN bases within two reads' noise,
    covers the one-sided walk's own junction with MARGIN on each side and covers a junction of the hit walk the
    same way is that walk, offered here as a candidate that costs no operation (it is already a record elsewhere:
    the reads it explains were its reads): the one-sided row then has no exclusive read and is unsupported,
    its graph_other naming the remote walk. Never a row of this component."""
    if remote is None:
        return []
    aligner, meta = remote
    out, seen = [], set(comp)
    for c in cands:
        if c.ref or c.kind != "row":
            continue
        for f in c.forms:
            if not f.one_sided:
                continue
            for h in aligner.map(f.seq):
                if h.strand != 1 or h.ctg not in meta:
                    continue
                j, rf = meta[h.ctg]
                if j in seen or h.mlen < MIN_TAIL + MARGIN:
                    continue
                if h.NM > error_budget(h.q_en - h.q_st, ANALYSIS_BAR, reads=2):
                    continue
                if not (h.q_st + MARGIN <= f.one_sided_mark <= h.q_en - MARGIN):
                    continue
                covered = [jid for jid, ms in rf.marks.items() if jid[0] == j
                           and any(h.r_st + MARGIN <= m <= h.r_en - MARGIN for m in ms)]
                at = _query_to_target(h, f.one_sided_mark)
                if not covered or at is None:
                    continue
                seen.add(j)
                # a copy of the indexed form for this component, with the one-sided row's junction marked where it
                # falls on the remote walk, so the reads that choose the remote walk count as reads crossing THIS
                # row's junction (graph_other names the walk they went to)
                own = [jid for jid in f.marks if jid[0] == c.rows[0]]
                rf2 = replace(rf, marks={k: list(v) for k, v in rf.marks.items()}, zones=list(rf.zones))
                for jid in own:
                    rf2.marks[jid] = sorted(set(rf2.marks.get(jid, [])) | {at})
                out.append(Cand(f"remote:row{j}", (j,), [rf2], n_ops=0, kind="remote", junctions=covered,
                                note=f"the walk of row {j} explains the reads of {c.label} ({h.mlen} matched bases)"))
    return out


def _query_to_target(h, qpos: int) -> Optional[int]:
    """The target position of query position qpos on a mappy hit (forward strand), through its cigar."""
    q, r = h.q_st, h.r_st
    for n, op in h.cigar:
        if op == 0:
            if q <= qpos < q + n:
                return r + (qpos - q)
            q += n; r += n
        elif op == 1:
            if q <= qpos < q + n:
                return r
            q += n
        elif op == 2:
            r += n
    return r if qpos == q else None


# -------------------------------------------------------------------------------------------------------- reads
def fetch_reads(bam, contig: str, junctions: list, clen: int, cap: int = READ_CAP) -> dict:
    """{read name: its alignments overlapping a junction +- MARGIN, the primary first}: not secondary
    (2026-09-18), with a sequence, a supplementary only when soft clipped. EVERY alignment of a read is kept, not
    one per read: at an inversion's junction the read's primary (the inverted segment) and its supplementary (the
    flank) both touch the junction, and only the alignment clipped on the row's side can be fitted to a one-sided
    walk - keeping the primary alone left the clip at the inversion's other junction with "no read crosses a
    junction". The cap is PER JUNCTION, deterministic by sha1(name): a component of 32 rows and 43 junctions holds
    4,000 reads (hostblock s1), and a cap on the component kept one read in eight at every junction, so a 16-read
    deletion had one carrier left and no walk (own_exclusive_if_alone=1); every junction keeps its own evidence."""
    reads: dict = {}
    for j in junctions:
        here: dict = {}
        for a in bam.fetch(contig, max(j - MARGIN, 0), min(j + MARGIN, clen)):
            if a.is_unmapped or a.is_secondary or a.query_sequence is None:
                continue
            if a.is_supplementary and (a.cigartuples is None or any(op == 5 for op, _ in a.cigartuples)):
                continue
            here.setdefault(a.query_name, []).append(a)
        if len(here) > cap:
            keep = sorted(here, key=lambda n: hashlib.sha1(n.encode()).hexdigest())[:cap]
            here = {n: here[n] for n in keep}
        for n, alns in here.items():
            have = reads.setdefault(n, [])
            for a in alns:
                if not any(b.reference_start == a.reference_start and b.is_supplementary == a.is_supplementary
                           and b.cigarstring == a.cigarstring for b in have):
                    have.append(a)
    for n in reads:
        reads[n].sort(key=lambda a: (a.is_supplementary, a.reference_start))
    return reads


def _junction_insertion(a, refpos: int, side: str) -> Optional[int]:
    """The query index where alignment `a` writes an INSERTION of >= LARGE bases at the junction before 0-based
    reference position `refpos` (the op's target position within CLIP_SLACK of it; the closest such op): R (host on
    the left) = the first inserted base, the base a clip there would begin with; L (host on the right) = the first
    base after the insertion, the base a clip there would end before. None when no such insertion sits there (a
    deletion at the junction, an indel elsewhere in the window, no indel). Hard clips are not in the query sequence
    and advance nothing."""
    q, r, best = 0, a.reference_start, None
    for op, n in a.cigartuples or ():
        if op in (0, 7, 8):                            # M / = / X
            q += n; r += n
        elif op == 4:                                  # S
            q += n
        elif op == 1:                                  # I at target position r
            if n >= LARGE and abs(r - refpos) <= CLIP_SLACK and (best is None or abs(r - refpos) < best[0]):
                best = (abs(r - refpos), q if side == "R" else q + n)
            q += n
        elif op in (2, 3):                             # D / N
            r += n
        if r > refpos + CLIP_SLACK:
            break
    return best[1] if best else None


def _one_sided_query(a, seq: str, form: Form) -> Optional[str]:
    """The sub-read a one-sided form is fitted with: the read up to where the form's knowledge ends. Two alignments
    break at the form's junction: one soft clipped there (its R clip at one_sided_ref for an R form, its L clip for
    an L form; the read is cut where its alignment ends plus the tail), and one that runs THROUGH the junction
    writing an INSERTION of >= LARGE bases at it (within CLIP_SLACK; a CIGAR insertion spanning the whole insert:
    M-A, C12, repeat_seed 61449 sim8445, grid_v4 1113111 sim623) - cut where the insertion begins (R) / ends (L)
    plus the tail, the same sub-read a clipped read gives. Only an insertion: a deletion starting at the junction or
    an unrelated indel elsewhere in the crossing window is another event's evidence, not this walk's (review fix
    2). Without the second the read crossed the junction on the complete walk and could not fit the demoted walk of
    that same junction, which then died on its clipped reads alone. Any other alignment (one crossing the reference
    at the junction included) takes no part: None."""
    W = len(seq)
    lclip, rclip = _clips(a)
    ref_ = form.one_sided_ref
    tail = len(form.seq) - form.one_sided_mark if form.one_sided == "R" else form.one_sided_mark
    clipped = rclip if form.one_sided == "R" else lclip
    edge = a.reference_end if form.one_sided == "R" else a.reference_start
    if clipped and abs(edge - ref_) <= CLIP_SLACK:
        return seq[: (W - rclip) + min(rclip, tail)] if form.one_sided == "R" else seq[lclip - min(lclip, tail):]
    if not (a.reference_start + MARGIN <= ref_ <= a.reference_end - MARGIN):
        return None
    qj = _junction_insertion(a, ref_, form.one_sided)
    if qj is None:
        return None                                    # no insertion at the junction: the read is not this walk's
    return seq[: qj + min(W - qj, tail)] if form.one_sided == "R" else seq[qj - min(qj, tail):]


def _fit_form(a, seq: str, form: Form, bar: float, core: bool = False) -> Optional[tuple]:
    """(explained bases, edits, crossed junction ids, supporting junction ids, crossed marks as (junction id, form
    position)) of one read against one form, or None beyond the read's budget. The supporting ids are the crossed ids
    minus a DUP junction the read crosses without reaching a host flank (5c). A one-sided form is fitted with the read up to where the form's knowledge ends (`_one_sided_query`: an
    alignment clipped at the form's junction, or one running through it with the event written as an operation)."""
    if form.one_sided in ("R", "L"):
        if core:
            return None
        q = _one_sided_query(a, seq, form)
        if q is None:
            return None
    elif core:
        # the CORE fit (ont `unplaced_ends`): an unplaced end is ONE end of the read, so the read is tried without its
        # left clip, without its right clip and without both, and the candidate that explains the most bases is the
        # core fit (ties: fewer edits). Without both is the read the alignment placed; without ONE clip is the read
        # that keeps the other clip, which then has to be explained by the walk like any whole read's bases (the
        # event's own sequence, or the candidate fails): a read that crosses one junction of an insertion longer than
        # its anchor shows the insert AS a soft clip, and when its other end is unplaced the both-clips core drops the
        # insert, crosses no mark and the read that proves the junction is lost (ont_core_one_end_impl_2026-12-13).
        # A candidate cannot make a read support a walk it does not cross (the crossed marks are those of the
        # candidate's own placement on the form, as for a whole read), and its explained bases never exceed the whole
        # read's (it is a part of it). A read with one clip has one candidate, the read without it; a read without
        # clips has none.
        lclip, rclip = _clips(a)
        W = len(seq)
        spans = [(lclip, W - rclip)] + ([(0, W - rclip), (lclip, W)] if lclip and rclip else [])
        best = None
        for st, en in spans:
            r = _fit_query(seq[st:en], form, bar)
            if r is not None and (best is None or (-r[0], r[1]) < (-best[0], best[1])):
                best = r
        return best
    else:
        q = seq
    return _fit_query(q, form, bar)


def _fit_query(q: str, form: Form, bar: float) -> Optional[tuple]:
    """`_fit_form`'s fit of one query sequence (a whole read, a core, a sub-read) against one form."""
    if not q:
        return None
    budget = error_budget(len(q), bar, reads=1)
    r = _fit_away_from_junctions(q, form, budget)
    if form.inverted:
        r2 = _fit_away_from_junctions(_reverse(q), form, budget)
        if r2 is not None and (r is None or r2[0] < r[0]):
            r = r2
    if r is None:
        return None
    edits, t_st, t_en, cigar, explained = r
    # a junction is where a walk is right or wrong: a read whose placement covers a mark of the form (MARGIN on
    # each side) and does NOT cross it there - >= LARGE inserted + deleted bases at the mark - is a read the walk
    # is wrong for, however small the run against the read's budget. Without this a read carrying a 60 bp deletion
    # beside a called 150 bp insertion "fitted" the insertion's walk alone (60 edits within an 11 kb read's budget),
    # the compound walk cost more than those edits, and the deletion's row lost every carrier (M63's class: the
    # HG002 50-155 bp events swallowed by a called neighbour).
    spanned = [m for ms in form.marks.values() for m in ms if t_st <= m - MARGIN and t_en >= m + MARGIN]
    if any(not crosses(t_st, t_en, cigar, m) for m in spanned):
        return None
    marks = {(jid, m) for jid, ms in form.marks.items() for m in ms if crosses(t_st, t_en, cigar, m)}
    crossed = {jid for jid, _ in marks}
    # round 28, 5c (M60): a tandem duplication's junction S|S is also the junction of a free circle, a concatemer or
    # an array of the element elsewhere, whose reads align onto the single host copy and cross the mark without ever
    # touching the host; a read SUPPORTS the duplication only when its placement also reaches a host flank base
    # (MARGIN beyond either end of the doubled unit). A read that crosses S|S inside the doubled unit alone is still
    # EXPLAINED by the walk (it is a read of the doubled molecule, placed at the host by the reads that reach it):
    # `crossed` keeps the junction, `supports` drops it. Dropping it from `crossed` made such a read no fit of the
    # DUP walk at all, so it was unexplained there and became the exclusive read of a one-sided clip row describing
    # the same S|S junction, which the solver then chose beside the DUP (stress_circle s2 682311: a second record of
    # DUP_49, 4 "exclusive" reads that fit the duplication end to end).
    supports = set(crossed)
    for jid, a_, b_ in form.dup_spans:
        if jid in supports and not (t_st <= a_ - MARGIN or t_en >= b_ + MARGIN):
            supports.discard(jid)
    return explained, edits, crossed, supports, marks


def _fit_away_from_junctions(q: str, form: Form, budget: float) -> Optional[tuple]:
    """The read against the form. First edlib end to end (HW, the read inside the form, bounded by the read's
    budget so a failing pair stops early); a read within its budget fits. A read beyond it is re-examined with
    minimap2 (mappy, map-hifi, the form as the target), whose alignment writes a long gap as ONE operation (edlib
    trades a long gap for scattered runs between chance matches): then an indel run of >= LARGE bases outside
    every ZONE of the form (the marks and every candidate's event span, each with MARGIN) is another event the
    read carries, not an error of this fit (the rule signals.read_identity applies to a read's identity), and is
    left out; mismatches, short indels, anything inside a zone and every unaligned read base (unless the read runs
    off the form's end) count in full - a walk explains a read or it does not, and a junction is where a walk is
    right or wrong (a clean carrier of B against the walk A + B pays A's bases at A's junction and does not fit)."""
    r = edlib.align(q, form.seq, mode="HW", task="path", k=int(budget))
    if r["editDistance"] >= 0 and r["locations"]:
        t_st, t_en = r["locations"][0]
        return r["editDistance"], t_st, t_en + 1, r["cigar"] or "", len(q)
    return _fit_with_minimap(q, form, budget)


def _fit_with_minimap(q: str, form: Form, budget: float) -> Optional[tuple]:
    import mappy
    if getattr(form, "_idx", None) is None:
        form._idx = mappy.Aligner(seq=form.seq, preset=platform.active().map_preset, n_threads=1)
    hits = [h for h in form._idx.map(q) if h.strand == 1]
    if not hits:
        return None
    h = max(hits, key=lambda h: h.q_en - h.q_st)
    zones = form.zones or [(m - MARGIN, m + MARGIN) for ms in form.marks.values() for m in ms]

    def inside(p: int, n: int = 0) -> bool:
        return any(lo <= p + n and p <= hi for lo, hi in zones)
    edits, indel, pos = 0, 0, h.r_st
    for n, op in h.cigar:
        if op == 0:
            pos += n
        elif op == 2:
            indel += n
            if n < LARGE or inside(pos, n):
                edits += n
            pos += n
        elif op == 1:
            indel += n
            if n < LARGE or inside(pos):
                edits += n
    edits += max(h.NM - indel, 0)                           # mismatches
    # a walk must explain the WHOLE read: unaligned read bases count, except where the read runs off the end of
    # the form (a partial fit of a read half of which belongs elsewhere is no explanation: 258_L 154828, where a
    # 292-base fit of a deletion carrier onto a walk 10 kb away, inside an IS copy, took the read from its own walk)
    if h.q_st and h.r_st > CLIP_SLACK:
        edits += h.q_st
    if h.q_en < len(q) and h.r_en < len(form.seq) - CLIP_SLACK:
        edits += len(q) - h.q_en
    if edits > budget:
        return None
    return edits, h.r_st, h.r_en, h.cigar_str, h.q_en - h.q_st


# ------------------------------------------------------------------------------------------------------ select
MU_EPS, LAMBDA = 0.02, 1e-6      # mu = 1 / min_support + MU_EPS: min_support unexplained reads outweigh any one walk (<= 1 + 0.001 * MAX_GROUP)


# The walks MEETING: what big-events / extend record when a row's two junctions were joined by reads, in the column
# `closed_by` (haplotype.rows_from_path writes its path's `by` for a TWO-SIDED path; cmd_extend "extension" for a
# closed walk). Tables older than the column carry it only in the status text ("<by>: <TYPE> from the described
# haplotype", "bridged after"), read as the fallback. junction_consensus = the reads' own windows anchored in host on both sides,
# crossing_read = a read crossing the whole insertion, bridged_allele = two sides' tails overlapping, extension = the two
# walks overlapping or both landed and agreeing.
CLOSED_BY = ("junction_consensus", "crossing_read", "bridged_allele", "extension")
_DESCRIBED = re.compile(r"(?:^|; )(\w+): [A-Z_]+ from the described haplotype")


def closure_evidence(status, closed_by=None) -> str:
    """How the row's two junctions were proven to belong to one walk ('' when nothing joined them). The writers record
    it in the column `closed_by` (haplotype.rows_from_path from its path's `by`, cmd_extend's closures); when the
    table has that column (closed_by not None) it alone decides, so a rewording of a status text cannot turn R1 off
    (review fix 4). The status text is read only for tables written before the column existed. Pairs by distance or
    by target-site geometry, one-sided rows, foreign walks and split-back sides carry none."""
    if closed_by is not None:
        cb = closed_by if isinstance(closed_by, str) else ""
        return cb if cb in CLOSED_BY else ""
    if not isinstance(status, str) or not status:
        return ""
    if status.startswith("bridged after "):
        return "extension"
    m = _DESCRIBED.search(status)
    return m.group(1) if m and m.group(1) in CLOSED_BY else ""


@dataclass(frozen=True)
class WalkRule:
    """How a walk's required junctions are counted (`walk_support`): `groups` = ((junction indices, closed?), ...),
    one group per row whose junctions the walk requires; `jids` = the junction ids in XJ column order; `keys` = the
    PHYSICAL junction behind each id, a frozenset of (0-based reference position, host side) in the same order (M180:
    two walks of different rows that join the same reference base from the same side hold one junction, whatever
    their ids)."""
    groups: tuple
    jids: tuple = ()
    keys: tuple = ()

    @property
    def all_keys(self) -> frozenset:
        return frozenset().union(*self.keys) if self.keys else frozenset()


def walk_rules(cands: list, closed, keys_of: Optional[dict] = None) -> list:
    """One WalkRule per candidate column: its required junctions grouped by the row claiming them, a group closed
    when that row's walks met (`closure_evidence`); `keys_of` = {junction id: frozenset((reference position, host
    side))} (`junction_keys`), the physical junction behind every id (M180); without it a rule carries no keys and a
    junction is held by its id alone."""
    out = []
    for c in cands:
        by_row: dict = {}
        for k, jid in enumerate(c.junctions):
            by_row.setdefault(jid[0], []).append(k)
        keys = tuple(keys_of.get(jid, frozenset()) for jid in c.junctions) if keys_of else ()
        out.append(WalkRule(tuple((tuple(ks), r in closed and len(ks) > 1) for r, ks in by_row.items()),
                            tuple(c.junctions), keys))
    return out


def junction_keys(df: pd.DataFrame, cands: list) -> dict:
    """{junction id: frozenset((0-based reference position, host side))} for every junction id the candidates require
    whose row is in the table: the PHYSICAL junction behind the id (M180, 2026-11-04). Ids are per row (`row_junction_ids`
    gives (row, k)), so the junction two alleles of one site share (an insertion at p and a replacement ending at p that
    carry the same insert: insert end | p + 1) has two ids; a read crossing only that junction fits both walks
    identically, and `evaluate_choice` must count that tie for both (the M-B rule), which needs the walks to know they
    hold one junction. A deletion's one id sits at two positions (both sides of the gap) and keeps both."""
    out: dict = {}
    for c in cands:
        for jid in c.junctions:
            if jid in out or jid[0] not in df.index:
                continue
            out[jid] = frozenset((p, side) for j2, p, side in _ids_of(df, jid[0]) if j2 == jid)
    return out


def walk_support(M: np.ndarray, rule: Optional[WalkRule] = None) -> int:
    """THE support of a walk (shuai, 2026-10-08; one definition read by the search's pruning, its feasibility test and
    the demotion of a walk to a one-sided breakpoint, so they cannot disagree). M[r, k] = read r counts at the k-th
    required junction (the reads that fit and cross it, or the exclusive ones under a choice). Per row of the walk:
    a row whose walks MET (closed: an overlap, both landed and agreeing, a crossing read) stands on the DISTINCT
    reads crossing any of its junctions, provided every junction has at least one (a junction no read crosses is
    unproven, whatever closed the walk); a row whose junctions nothing joined stands on the minimum over its
    junctions (each junction its own min_support: two unrelated one-sided breakpoints paired by distance are no
    walk on one read each). The walk's support is the minimum over its rows. Without a rule every junction is its
    own group (the minimum over junctions)."""
    if not M.shape[1]:
        return 0
    if rule is None:
        return int(M.sum(axis=0).min())
    vals = []
    for ks, closed in rule.groups:
        sub = M[:, list(ks)]
        per = sub.sum(axis=0)
        if closed:
            vals.append(int(sub.any(axis=1).sum()) if per.min() >= 1 else 0)
        else:
            vals.append(int(per.min()))
    return min(vals)


def _any_cross(XJ: list, R: int) -> np.ndarray:
    """X[r, c] = read r crosses some required junction of candidate c."""
    return np.stack([xj.any(axis=1) if xj.shape[1] else np.zeros(R, dtype=bool) for xj in XJ], axis=1)


def evaluate_choice(S: list, E: np.ndarray, D: np.ndarray, XJ: list, weights: np.ndarray, min_support: int,
                    rules: Optional[list] = None):
    """The objective of one choice S of candidate columns (column 0 = the reference, always in S): every read goes
    to the chosen candidate it fits best (most explained bases, then fewest edits); a candidate's support is
    `walk_support` of the reads that count for it at each required junction they cross (XJ[c][r, k] = read r
    crosses the k-th required junction of c; rules[c] = how its junctions are counted and their ids, None = the
    minimum over them, no ids). A read counts for c at junction j when its best is STRICTLY c, or when it is TIED
    between c and other chosen walks that ALL hold junction j (M-B, C12): the read proves that junction whichever
    walk it is on (a read crossing B's outer junction fits B and the compound A + B identically, and both need it;
    counting it for neither made the compound and its own member exclusive of each other, stress_near s3 227955).
    A walk holds j when it requires j's id or a junction at the same reference position and host side (the physical
    junction, `junction_keys`; M180: an insertion at p and a replacement ending at p carrying the same insert share
    the junction insert | p + 1 under two ids, and the reads crossing only it are evidence for both). A tie with a
    walk that does not hold j - the reference, unrelated walks - counts for nobody. Two records of one event hold
    every junction together and are both feasible on their ties; the objective (one walk cheaper than two for the
    same reads) and `collapse_walks` keep one and the other is a duplicate.
    cost = the chosen walks' weights + (1 / min_support + eps) per read no chosen walk explains + 1e-6 per edit;
    feasible when every chosen walk's support is >= min_support. Returns (cost, feasible, {column: support})."""
    R = D.shape[0]
    mu = 1.0 / max(min_support, 1) + MU_EPS
    cols = np.array(S)
    k = np.where(np.isfinite(D[:, cols]), -E[:, cols] * 1e6 + D[:, cols], np.inf)   # R x |S|
    order = np.argsort(k, axis=1)
    best = order[:, 0]
    rows = np.arange(R)
    bk = k[rows, best]
    explained = np.isfinite(bk)
    second = k[rows, order[:, 1]] if len(S) > 1 else np.full(R, np.inf)
    exclusive = explained & (bk < second)
    chosen_col = cols[best]
    # the tied reads: their best key is shared by two or more chosen walks
    tied = (k == bk[:, None]) & (explained & ~exclusive)[:, None] if len(S) > 1 and rules is not None else None
    any_tie = tied is not None and bool(tied.any())
    support = {}
    for pos, c in enumerate(S):
        own = exclusive & (best == pos)
        M = own[:, None] & XJ[c]
        if any_tie and rules[c].jids and tied[:, pos].any():
            for kk, jid in enumerate(rules[c].jids):
                keys = rules[c].keys[kk] if kk < len(rules[c].keys) else frozenset()
                holders = np.array([jid in rules[cc].jids or bool(keys and keys & rules[cc].all_keys) for cc in S])
                ok = tied[:, pos] & ~(tied & ~holders[None, :]).any(axis=1)     # every walk it is tied on holds jid
                M[:, kk] |= ok & XJ[c][:, kk]
        support[c] = walk_support(M, rules[c] if rules is not None else None)
    # a read's cost on its walk: edits plus the bases the walk leaves unexplained (a partial fit of a read whose
    # tail belongs to another walk of the site must lose to the walk that explains the whole read)
    col = np.where(explained, chosen_col, 0)
    edits = np.where(explained, D[rows, col] + (E.max(axis=1) - E[rows, col]), 0.0)
    cost = float(weights[cols].sum()) + mu * float((~explained).sum()) + LAMBDA * float(edits.sum())
    feasible = all(support[c] >= min_support for c in S if c != 0)
    return cost, feasible, support


def _interaction_groups(masks: list, live: list) -> list:
    """Candidates that share a fitting read must be decided together; candidates sharing none are independent
    (the objective is a sum over reads and walks, and a read's term depends only on the chosen candidates it
    fits), so the search runs per group and the optimum is the union of the group optima."""
    parent = {c: c for c in live}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]; c = parent[c]
        return c
    for i, c1 in enumerate(live):
        for c2 in live[i + 1:]:
            if masks[c1] & masks[c2]:
                parent[find(c1)] = find(c2)
    groups: dict = {}
    for c in live:
        groups.setdefault(find(c), []).append(c)
    return [sorted(g) for g in groups.values()]


def crossing_fits(D: np.ndarray, XJ: list) -> list:
    """Per candidate, per required junction: the reads that fit the candidate and cross that junction."""
    fits_any = np.isfinite(D)
    return [[int((xj[:, j] & fits_any[:, c]).sum()) for j in range(xj.shape[1])] for c, xj in enumerate(XJ)]


def walk_fits(D: np.ndarray, XJ: list, rules: Optional[list] = None) -> list:
    """Per candidate: `walk_support` of the reads that FIT it (any assignment), the most support it could ever have."""
    fits_any = np.isfinite(D)
    return [walk_support(fits_any[:, c][:, None] & xj, rules[c] if rules is not None else None) for c, xj in enumerate(XJ)]


def select(E: np.ndarray, D: np.ndarray, XJ: list, weights: np.ndarray, min_support: int,
           node_budget: int = NODE_BUDGET, dead: set = frozenset(), rules: Optional[list] = None) -> tuple[list, dict, bool]:
    """Exact selection. E[r, c] explained bases, D[r, c] edits (D = inf where read r does not fit candidate c),
    XJ[c][r, k] = read r crosses the k-th required junction of candidate c; column 0 is the reference (always
    chosen, weight 0, no required junction); rules[c] = how c's junctions are counted (`walk_support`). Returns
    (chosen columns, {col: exclusive support}, proven optimal?)."""
    R, C = D.shape
    fits_any = np.isfinite(D)
    X = _any_cross(XJ, R)
    mu = 1.0 / max(min_support, 1) + MU_EPS
    # a candidate whose support over its FITTING reads is below min_support can never meet the constraint (its
    # exclusive support is at most that, walk_support being monotone in the reads counted), so no feasible choice
    # holds it: it leaves the search. With every row pair a read could span proposed as a walk, most pair
    # candidates are of this kind, and keeping them in the tree exhausted the node budget on the host-block set
    # (84 of 121 rows heuristic) for nothing.
    wf = walk_fits(D, XJ, rules)
    live = [c for c in range(1, C) if c not in dead and wf[c] >= min_support]
    masks = [int.from_bytes(np.packbits(fits_any[:, c]).tobytes(), "big") for c in range(C)]
    all_mask = int.from_bytes(np.packbits(np.ones(R, dtype=bool)).tobytes(), "big")

    def evaluate(S: list):
        return evaluate_choice(S, E, D, XJ, weights, min_support, rules)

    # a component is rows linked within one read's reach, which chains rows no read connects (hostblock_s2: 27 rows
    # over 190 kb, 64 walks, one tree of 2^64 subsets); the objective only couples candidates sharing a read, so
    # the search runs per interaction group and each group's tree is small enough to finish within the budget.
    chosen_all, proven_all = [0], True
    for group in _interaction_groups(masks, live):
        # greedy start
        S = [0]
        cur, _, sup = evaluate(S)
        improved = True
        while improved:
            improved = False
            best_move = None
            for c in group:
                if c in S:
                    continue
                cost, feas, _ = evaluate(S + [c])
                if feas and cost < cur - 1e-12 and (best_move is None or cost < best_move[0]):
                    best_move = (cost, c)
            if best_move is not None:
                S.append(best_move[1]); cur = best_move[0]; improved = True
        for c in list(S):
            if c == 0:
                continue
            T = [x for x in S if x != c]
            cost, feas, _ = evaluate(T)
            if feas and cost < cur - 1e-12:
                S, cur = T, cost
        best_S, best_cost = S, cur
        # branch and bound over the group's candidates by decreasing crossing fits. The bound at a node is the
        # walks chosen so far plus mu per read that NO candidate still available can explain: the fit sets are bit
        # masks (one int per candidate) and the union of the remaining candidates is precomputed per depth, so a
        # node costs a few big-int operations, not a numpy pass over the whole matrix (the first version did that
        # pass at every node and counted only the leaves against the budget: a 59-row component ran for hours).
        # Reads outside the group add the same constant to every cost and bound of this tree.
        order = sorted(group, key=lambda c: -int((X[:, c] & fits_any[:, c]).sum()))
        rest_union = [0] * (len(order) + 1)
        for k in range(len(order) - 1, -1, -1):
            rest_union[k] = rest_union[k + 1] | masks[order[k]]
        n_nodes = [0]
        proven = [True]

        def dfs(k: int, S_: list, w: float, su: int):
            nonlocal best_S, best_cost
            n_nodes[0] += 1
            if n_nodes[0] > node_budget:
                proven[0] = False
                return
            bound = w + mu * (all_mask & ~(su | rest_union[k])).bit_count()
            if bound >= best_cost - 1e-12:
                return
            if k == len(order):
                cost, feas, _ = evaluate(S_)
                if feas and cost < best_cost - 1e-12:
                    best_S, best_cost = list(S_), cost
                return
            c = order[k]
            dfs(k + 1, S_ + [c], w + float(weights[c]), su | masks[c])     # include first: big walks explored early
            dfs(k + 1, S_, w, su)

        dfs(0, [0], 0.0, masks[0])
        chosen_all += [c for c in best_S if c != 0]
        proven_all = proven_all and proven[0]
    _, _, support = evaluate(sorted(chosen_all))
    return sorted(chosen_all), support, proven_all


# ----------------------------------------------------------------------------------------------- the component
def _read_ident(alns: list) -> Optional[float]:
    """The read's own identity (signals.read_identity, event gaps excluded): the primary's when it is among the
    fetched alignments; when only soft-clipped supplementaries touch the junctions (a read whose primary lies
    elsewhere on the contig), the best of them. The one definition for the fit budget and for the identity
    statistics of a record the graph rewrites (M171)."""
    idents = [read_identity(b) for b in alns if not b.is_supplementary] or [read_identity(b) for b in alns]
    return max((x for x in idents if x is not None), default=None)


def fit_matrix(cands: list, reads: dict, names: Optional[list] = None, core: bool = False) -> tuple:
    """Every read against every walk within its reach: (names, E, D, XJ, cross_ids, cross_marks) with E[r, c]
    explained bases, D[r, c] edits (inf = no fit within the read's own budget), XJ[c][r, k] = the read crosses the
    k-th required junction of walk c, cross_ids[(r, c)] = the junction ids the read crosses AND supports on walk c
    (5c), cross_marks[(r, c)] for the REFERENCE candidate = the (junction id, 0-based reference position) marks the
    read crosses on it (a deletion's one id sits at two reference positions: GRAPH_AF's observation points, M172)."""
    names = names or sorted(reads)
    R, C = len(names), len(cands)
    E = np.zeros((R, C)); D = np.full((R, C), np.inf)
    XJ = [np.zeros((R, len(c.junctions)), dtype=bool) for c in cands]
    cross_ids: dict = {}                  # (read index, cand index) -> junction ids crossed
    cross_marks: dict = {}                # (read index, ref cand index) -> {(junction id, reference position)}
    for ri, n in enumerate(names):
        alns = reads[n]
        a = alns[0]                                              # the primary when the junctions hold it
        seq = a.query_sequence.upper()
        L = len(seq)
        ident = _read_ident(alns)
        bar = min(ident if ident is not None else 0.99, ANALYSIS_BAR)
        lo_r = min(b.reference_start for b in alns) - L
        hi_r = max(b.reference_end for b in alns) + L
        two_sided_alns = alns[:1] if not a.is_supplementary else alns
        if core and not any(any(_clips(b)) for b in two_sided_alns):
            continue
        for ci, c in enumerate(cands):
            best, best_form = None, None
            for form in c.forms:
                if not form.remote and (form.ref_hi < lo_r or form.ref_lo > hi_r):
                    continue                                     # out of the read's reach: nothing to say
                # a one-sided walk is fitted with the alignment clipped at the row's junction (the clip faces the
                # junction on one of the read's alignments; `_fit_form` refuses the others); a two-sided walk with
                # the primary, whose sequence is the read in reference orientation - or, when no primary touches
                # the junctions, with every alignment (each gives the read in its own orientation)
                for b in (alns if form.one_sided else two_sided_alns):
                    r = _fit_form(b, b.query_sequence.upper() if b is not a else seq, form, bar, core)
                    if r is None:
                        continue
                    if best is None or (-r[0], r[1]) < (-best[0], best[1]):
                        best, best_form = r, form
            # a read speaks about a walk only where it crosses a junction of the walk's form: a fit that crosses
            # none (a read at the far end of a form 19 kb from its own junction, fitted by its first kilobase
            # with the rest running off the form's end) explains nothing about this site and is no fit (near_s2
            # 944331: an 18-read deletion lost its carriers to such partial fits on a chosen walk far away)
            if best is None or not best[2]:
                continue
            # ... and a walk EXPLAINS a read only where the read crosses one of the walk's OWN junctions. A form is a
            # finite window and a read running off its end pays nothing for the bases outside it, so a form whose
            # window ends before the junction the read carries could "explain" the read with its first kilobases
            # when the read crossed some OTHER row's mark on it (circle s3 602892: the carriers of a 25 kb deletion
            # whose START lies inside a 908 bp partial copy of the element cross START cleanly on every form, and
            # the junction form of a 40 kb insertion 10 kb upstream, ending 700 bp past START, explained them with
            # 1.9 kb of 3.3 kb aligned; the deletion's walk became unnecessary and the deletion unsupported). The
            # reference form carries every row's junction, so a read crossing any mark on it is a reference read.
            held = set(c.rows) | set(c.dup_rows)
            own_cross = c.ref or any(jid[0] in held for jid in best[2])
            if not own_cross:
                continue
            E[ri, ci], D[ri, ci] = best[0], best[1]
            # the walk explains the read (E, D) wherever it crosses one of the walk's junctions; it COUNTS the read
            # (XJ, cross_ids: walk_support, graph_support, graph_ref) only at the junctions the read supports (5c: a
            # DUP junction crossed inside the doubled unit alone explains the read and proves nothing)
            cross_ids[(ri, ci)] = best[3]
            if c.ref:                     # a reference form is a plain window: form position + ref_lo = reference position
                cross_marks[(ri, ci)] = {(jid, best_form.ref_lo + m) for jid, m in best[4]}
            for k, jid in enumerate(c.junctions):
                if jid in best[3]:
                    XJ[ci][ri, k] = True
    return names, E, D, XJ, cross_ids, cross_marks


def decide_component(df: pd.DataFrame, comp: list, cut: bool, fa, bam, contig: str, clen: int, F: int, ins_of,
                     tails_of, min_support: int, comp_id: int, remote: Optional[tuple] = None) -> dict:
    out = {i: {c: "" for c in COLUMNS} for i in comp}
    cands, untested, clusters = build_candidates(df, comp, fa, contig, clen, F, ins_of, tails_of, min_support, bam=bam)
    for i, why in untested.items():
        out[i]["graph_status"], out[i]["graph_note"] = "untested", why
    tested = [i for i in comp if i not in untested]
    if not tested:
        return out
    cands += remote_candidates(cands, comp, remote)
    junctions = sorted({p for i in tested for _, p, _ in _ids_of(df, i)})
    reads = fetch_reads(bam, contig, junctions, clen)
    if not reads:
        for i in tested:
            out[i]["graph_status"], out[i]["graph_note"] = _no_walk_verdict(df, i, "no read overlaps the junctions")
        return out
    names, E, D, XJ, cross_ids, cross_marks = fit_matrix(cands, reads)
    # the rows whose walks met (R1): their junctions are counted together (walk_support)
    has_cb = "closed_by" in df.columns
    closed = {r for c in cands for r, _ in c.junctions if r in df.index and closure_evidence(
        df.at[r, "status"] if "status" in df.columns else "", df.at[r, "closed_by"] if has_cb else None)}
    keys_of = junction_keys(df, cands)
    rules = walk_rules(cands, closed, keys_of)
    # demotion: a walk that does not stand but is alive at some junctions keeps a one-sided walk per living junction,
    # fitted in a second pass over the same reads
    cf = crossing_fits(D, XJ)
    spans = [_event_span(str(df.at[i, "type"]), int(df.at[i, "start"]), int(df.at[i, "end"])) for i in comp
             if str(df.at[i, "type"]) != FOREIGN]
    extra = demoted_candidates(cands, D, XJ, rules, min_support, F, spans)
    if extra:
        _, E2, D2, XJ2, cross2, _ = fit_matrix(extra, reads, names)
        C0 = len(cands)
        cands = cands + extra
        keys_of.update(junction_keys(df, extra))
        rules = rules + walk_rules(extra, closed, keys_of)
        E, D, XJ = np.hstack([E, E2]), np.hstack([D, D2]), XJ + XJ2
        cross_ids.update({(ri, C0 + ci): v for (ri, ci), v in cross2.items()})
    def solve(E, D, XJ, cross_ids):
        R, C = len(names), len(cands)
        informative = np.array([any((ri, ci) in cross_ids for ci in range(C)) for ri in range(R)])
        keep = np.where(informative & np.isfinite(D).any(axis=1))[0]
        if len(keep) == 0:
            return None
        E, D, XJ = E[keep], D[keep], [xj[keep] for xj in XJ]
        X = _any_cross(XJ, len(keep))
        weights = np.array([c.weight for c in cands])
        collapsed = collapse_walks(cands, D, F)
        # a compound walk is a candidate only where a read fits it STRICTLY better than every member walk alone: the
        # reads carrying both operations are its evidence (a read of one member fits the compound form as well as the
        # member's, a tie, and with every row pair proposed as a walk such ties alone made nearly every pair live and the
        # search ran out of budget: hostblock s2, 88 rows heuristic). ONE such read makes it a candidate (shuai,
        # 2026-10-09; round 28 6b); min_support stays the bar at choice time (every chosen walk needs min_support
        # exclusive crossing reads), and a member without a walk of its own (a `repeat` row) is no bar at all.
        # "Carrying both operations" is a crossing, not a fit: the deciding read of a `pair` must cross a junction of EVERY
        # member row (round 28, 6b refined). A read crossing one member's junction and running a few bases into the other
        # member's piece (short of crossing it) also fits the compound strictly better, but carries one operation; with
        # that alone the compound stayed live, and since every member read ties onto it, its fit set welded the members'
        # interaction groups into one too large for the node budget (2678_C C11 9 -> 24 candidates, solver heuristic,
        # the 44.8 kb lower bound at 298116 lost; 1230_C C17 19 -> 28).
        single_col = {c.rows[0]: ci for ci, c in enumerate(cands) if len(c.rows) == 1 and not c.ref and c.kind in ("row",)}
        key_all = np.where(np.isfinite(D), -E * 1e6 + D, np.inf)
        dead = set(collapsed)
        for ci, c in enumerate(cands):
            if c.ref or len(c.rows) < 2:
                continue
            members = [single_col[r] for r in c.rows if r in single_col]
            if not members:
                continue
            better = key_all[:, ci] < key_all[:, members].min(axis=1)
            # a linked inversion joins two one-sided rows, each a truncated view of the inverted allele: a read crossing
            # ONE junction whose bases run past that row's known tail fits the linked walk better without carrying the
            # other junction. Its evidence that the two junctions are one molecule is the reads crossing BOTH (D7 review,
            # 2026-10-08: two BNDs of different molecules in inversion geometry pooled their support into one INV)
            if c.kind == "linked":
                carries = XJ[ci].all(axis=1)
            elif c.kind == "pair":
                carries = np.ones(len(keep), dtype=bool)
                for r in c.rows:
                    carries &= XJ[ci][:, [k for k, jid in enumerate(c.junctions) if jid[0] == r]].any(axis=1)
            else:
                carries = X[:, ci]
            if int((better & carries).sum()) < 1:
                dead.add(ci)
        # a mixed row's two-sided walk (round 28, 6a) is a candidate only where a read fits it strictly better than the
        # row's one-sided form at its unique junction: the repeat-side junction is proven by a read the one-sided form
        # cannot explain (one crossing it), never by reads both forms explain alike
        for ci, c in enumerate(cands):
            if c.kind != "demoted" or c.of is None or len(c.rows) != 1 or c.rows[0] not in single_col:
                continue
            own = single_col[c.rows[0]]
            if cands[own].label.split("=")[0] != c.of or own in dead:
                continue
            if not bool((key_all[:, own] < key_all[:, ci]).any()):
                dead.add(own)
        chosen, support, proven = select(E, D, XJ, weights, min_support, dead=dead, rules=rules)
        return keep, E, D, XJ, collapsed, chosen, support, proven

    sol = solve(E, D, XJ, cross_ids)
    if sol is not None and platform.active().unplaced_ends:
        # unplaced ends (ont): a read continues past what its own alignment placed (a terminal soft clip: the other half
        # of a chimeric molecule, a continuation into another locus, a second event on the molecule), and a whole-read
        # fit pays one edit per clipped base against a walk that does not hold the clip, so a carrier whose core is
        # clean fails the walk of its own event. The whole-read solution above decides which reads are FREE: a read
        # that no chosen walk explains WHOLE (E < its length: unexplained, or only a partial / one-sided fit). Only
        # a free read is fitted by its CORE (the bases its alignment placed, `fit_matrix(core=True)`), and only in the
        # cells where it has no whole fit; then the choice is made again. A read a chosen walk explains whole keeps
        # that explanation: a core fit (fewer explained bases) never competes with a whole-read fit of the same read,
        # so it cannot move a read onto the reference or onto another walk and starve the walk that explains the
        # whole of it (ont_gfit_losses_trace_2026-12-13).
        keep0, E0, D0, XJ0, _, chosen0, _, _ = sol
        pos = {int(r): k for k, r in enumerate(keep0)}
        cols0 = np.array(chosen0)
        whole = np.array([len(reads[n][0].query_sequence) for n in names])
        free = [ri for ri in range(len(names)) if ri not in pos or not (E0[pos[ri]][cols0] >= whole[ri]).any()]
        if free:
            fnames = [names[ri] for ri in free]
            _, Ec, Dc, XJc, crossc, marksc = fit_matrix(cands, reads, fnames, core=True)
            for k, ri in enumerate(free):
                for ci in range(len(cands)):
                    if np.isfinite(Dc[k, ci]) and not np.isfinite(D[ri, ci]):
                        E[ri, ci], D[ri, ci] = Ec[k, ci], Dc[k, ci]
                        for kk in range(XJ[ci].shape[1]):
                            XJ[ci][ri, kk] = XJc[ci][k, kk]
                        cross_ids[(ri, ci)] = crossc[(k, ci)]
                        if (k, ci) in marksc:
                            cross_marks[(ri, ci)] = marksc[(k, ci)]
            sol = solve(E, D, XJ, cross_ids)
    if sol is None:
        for i in tested:
            out[i]["graph_status"], out[i]["graph_note"] = _no_walk_verdict(df, i, "no read crosses a junction")
        return out
    keep, E, D, XJ, collapsed, chosen, support, proven = sol
    R, C = len(names), len(cands)
    # assignment under the chosen set, for the per-row counts
    cols = np.array(chosen)
    key = np.where(np.isfinite(D[:, cols]), -E[:, cols] * 1e6 + D[:, cols], np.inf)
    order = np.argsort(key, axis=1)
    best = order[:, 0]
    bk = key[np.arange(len(keep)), best]
    assigned = np.where(np.isfinite(bk), cols[best], -1)
    # the chosen walks a read fits equally well (its tied best): a read that cannot tell two chosen walks apart
    # still supports every operation BOTH hold
    tied = [tuple(int(cols[p]) for p in np.where(key[k_] == bk[k_])[0]) if np.isfinite(bk[k_]) else ()
            for k_ in range(len(keep))]
    unexplained = int((assigned < 0).sum())
    chosen_set = set(chosen)
    k_group = 0
    group_of: dict = {}
    for ci in chosen:
        c = cands[ci]
        if len(c.rows) > 1:
            k_group += 1
            for i in c.rows:
                group_of[i] = (f"G{k_group}", c.rows)
    n_dem = sum(1 for ci in chosen if cands[ci].kind == "demoted")
    n_rem = sum(1 for ci in chosen if cands[ci].kind == "remote")
    note = f"comp=C{comp_id} rows={len(tested)} walks={C - 1} reads={len(keep)} solver={'exact' if proven else 'heuristic'}" + \
           (f" unexplained={unexplained}" if unexplained else "") + (" cut" if cut else "") + \
           (f" demoted={n_dem}" if n_dem else "") + (f" collapsed={len(collapsed)}" if collapsed else "") + \
           (f" remote={n_rem}" if n_rem else "") + \
           " chosen=" + "|".join(cands[ci].label for ci in chosen if ci != 0)
    # per row: the chosen walk holding it (own, or a compound), the reads that chose it across this row's junction,
    # the reads that chose the reference across it, the reads that chose another walk across it
    own_cand = {}
    for ci, c in enumerate(cands):
        for i in c.rows + c.dup_rows:
            own_cand.setdefault(i, []).append(ci)
    holds = {ci: set(cands[ci].rows) | set(cands[ci].dup_rows) for ci in range(C)}
    rows_crossed = {k: {jid[0] for jid in v} for k, v in cross_ids.items()}
    counted: dict = {}           # row -> {read name: junction ids it crosses} for the reads graph_support counts
    folded_into: dict = {}       # duplicate row -> the chosen walk holding its event
    for i in tested:
        holders = [ci for ci in own_cand.get(i, []) if ci in chosen_set]
        complete = [ci for ci in holders if cands[ci].kind != "demoted"]
        # a chosen walk that records the row as one of ITS rows comes before one that holds it only as a duplicate: a
        # row is a duplicate when no chosen walk records its event (near s1 57307: the IS insertion of cells 1 / 3 / 5,
        # 65 reads, recorded by the chosen compound [IS][DEL 61396], was the duplicate of a 4-read REP whose walk
        # equals the compound [INS 57214][IS] of cell 3 and had collapsed it)
        own_ = [ci for ci in complete if i in cands[ci].rows]
        order = ([ci for ci in own_ if len(cands[ci].rows) == 1] + [ci for ci in own_ if len(cands[ci].rows) > 1]
                 + [ci for ci in complete if len(cands[ci].rows) == 1 and ci not in own_] + complete + holders)
        ci_sel = order[0] if order else None
        n_ref = sum(1 for k_ in range(len(keep)) if tied[k_] == (0,) and i in rows_crossed.get((int(keep[k_]), 0), ()))
        other: dict = {}
        n_own = 0
        for k_ in range(len(keep)):
            ts = tied[k_]
            if not ts or ts == (0,):
                continue
            crossing_here = any(i in rows_crossed.get((int(keep[k_]), ci), ()) for ci in ts)
            if not crossing_here:
                continue
            if all(i in holds[ci] for ci in ts):
                n_own += 1                                   # every walk the read may be on holds this operation
                counted.setdefault(i, {})[names[int(keep[k_])]] = set().union(
                    *(cross_ids.get((int(keep[k_]), ci), ()) for ci in ts))
            elif not any(i in holds[ci] for ci in ts):
                lab = cands[[ci for ci in ts if ci != 0][0]].label if any(ci != 0 for ci in ts) else "ref"
                other[lab] = other.get(lab, 0) + 1
        o = out[i]
        o["graph_ref"], o["graph_support"] = n_ref, n_own
        o["graph_other"] = ";".join(f"{lab}:{n}" for lab, n in sorted(other.items(), key=lambda kv: -kv[1])[:3])
        # GRAPH_AF counts the allele and the reference at the SAME points, as the VCF's AF does (M120, M172): the
        # record's junction ids at their reference positions (a deletion / duplication: one adjacency the reference
        # shows at POS and at END, the carriers counted at both; an insertion: two junctions at one position, each
        # with its own carriers; a replacement / inversion: two junctions at two positions). A reference read counts
        # at every point it crosses on the reference form; before, n_ref over the union of a deletion's two flanks
        # stood against carriers counted once, GRAPH_AF ~ s / (s + 2r) for a deletion longer than the reads.
        # GRAPH_REF stays the number of distinct reference reads. The objective (select) never sees these counts.
        pts = [(jid, p) for jid, p, _ in _ids_of(df, i)
               if any(f.map_ref(p) in f.marks.get(jid, ()) for f in cands[0].forms)]
        if pts:
            own_at = {jid: sum(1 for js in counted.get(i, {}).values() if jid in js) for jid in {j for j, _ in pts}}
            own_pts = [own_at[jid] for jid, _ in pts]
            ref_pts = [sum(1 for k_ in range(len(keep)) if tied[k_] == (0,) and pt in cross_marks.get((int(keep[k_]), 0), ()))
                       for pt in pts]
            tot = sum(own_pts) + sum(ref_pts)
            o["graph_af"] = round(sum(own_pts) / tot, 3) if tot else ""
        else:
            o["graph_af"] = round(n_own / (n_own + n_ref), 3) if n_own + n_ref else ""
        o["graph_note"] = note
        if ci_sel is not None:
            c = cands[ci_sel]
            if c.kind == "demoted":
                # the walk stands at one junction only: the row becomes that one-sided breakpoint with the walk's
                # own tail (a lone inversion junction, an insertion seen from one end, a pair with reads on one side)
                f = c.forms[0]
                jid = c.junctions[0]
                tail = f.seq[f.one_sided_mark:] if c.side == "R" else f.seq[:f.one_sided_mark]
                p = f.one_sided_ref if c.side == "R" else f.one_sided_ref + 1
                o["graph_status"], o["graph_hap"] = "demoted", c.label
                # the record's reads are the reads that chose the demoted walk across its one junction (`counted`,
                # graph_support's set): SUPPORT, the read list and the identity statistics are that junction's, not
                # the two-sided row's union (M171: SUPPORT 18 beside GRAPH_SUPPORT 4, AF overstated with it)
                live = list(counted.get(i, {}))
                o["rewrite"] = one_sided_rewrite(
                    df.loc[i], c.side, p, tail,
                    f"{str(df.at[i, 'type'])} {int(df.at[i, 'start'])}-{int(df.at[i, 'end'])}: graph: {c.note}; the walk "
                    f"stands at junction {jid[1]} only, reported as the one-sided breakpoint {c.side} {p} with the walk's "
                    f"own tail ({len(tail)} bp) and the {len(live)} reads crossing it",
                    reads=live, idents=[_read_ident(reads[n]) for n in live])
            elif i in c.dup_rows and i not in c.rows:
                o["graph_status"], o["graph_hap"] = "duplicate", c.label
                o["graph_other"] = f"same walk as row{c.rows[0]}"
                folded_into[i] = ci_sel
            else:
                o["graph_status"], o["graph_hap"] = "selected", c.label
            # a row a chosen compound walk holds is of that haplotype whichever chosen walk reports it: when its own
            # walk is chosen too (M140 lets a compound and its members stand together) it is reported through its
            # own walk and still carries the compound's group (review fix 3: stress_near s3 172790 lost its HAP tag)
            if i in group_of:
                o["graph_group"] = group_of[i][0]
        elif _no_own_walk(df, i):
            # a `repeat` row no chosen compound holds (6b): it had no walk of its own to lose, so the graph says
            # nothing about it; refine's verdict stands and vcf drops it as before
            o["graph_status"] = "untested"
            o["graph_note"] = "repeat row: no walk of its own, no chosen compound walk holds its operation"
        else:
            # unchosen: a duplicate when its crossing reads went to a chosen walk at the same place
            own_ci = next((ci for ci in own_cand.get(i, []) if cands[ci].rows == (i,) and cands[ci].kind == "row"), None)
            o["graph_hap"] = cands[own_ci].label if own_ci is not None else ""
            dup_of = None
            if other:
                lab, n = max(other.items(), key=lambda kv: kv[1])
                tot = sum(other.values()) + n_own + n_ref
                target = next((c for c in cands if c.label == lab), None)
                if (target is not None and target.kind != "foreign" and n * 2 >= tot and target.rows
                        and _near(df, i, target.rows[0])):
                    dup_of = target
            if dup_of is not None:
                o["graph_status"] = "duplicate"
                o["graph_other"] = f"reads went to {dup_of.label}:{other[dup_of.label]}"
                folded_into[i] = next(ci for ci, c in enumerate(cands) if c is dup_of)
            else:
                o["graph_status"] = "unsupported"
            if own_ci is not None:
                o["graph_note"] += " own_crossing_fits=" + "/".join(str(x) for x in cf[own_ci])
    for k, fold in fold_reads(df, folded_into, cands, counted, out).items():
        out[k]["fold"] = fold
    return out


def fold_reads(df: pd.DataFrame, folded_into: dict, cands: list, counted: dict, out: dict) -> dict:
    """A duplicate row is a second record of the event its chosen walk holds (a collapse of near-identical walks, an
    identical walk, a row whose crossing reads went to that walk): one event, one record, and the record's evidence
    is the UNION of the rows' reads. The fold moved only the row: graph_support counted the folded reads already
    (they chose the walk holding the kept row), while the printed SUPPORT / AF were the kept row's own list (run 7b
    near_s3 161848: 12 reads printed, 20 in the two rows; circle s2 666662: a REP of the compound DEL + INS, its 12
    reads carriers of both, folded into the compound walk and lost to both records). A folded row's read joins a
    kept row of the walk where the graph counts it for that row (`counted`, graph_support's reads: its chosen walks
    all hold the row and it crosses one of the row's junctions on them), at the junctions it crosses there (host
    side R -> support_l, L -> support_r, the convention of molecules and one_sided_rewrite); every count grows by
    the reads the kept list proves new: a list capped at MAX_READ_NAMES hides support - len(list) of the row's
    reads, which a folded read may be. The identity statistics stay the kept row's own: the table holds no per-read
    identity (signals.py's, `_identity_without` on stripped repeat blocks), and measuring the union again on the
    alignments the graph fetched is another number (circle s2 669248: id_min 0.9969 -> 0.9954 from the kept row's
    own reads alone). Returns {kept row: column updates}."""
    add: dict = {}
    for d, ci in folded_into.items():
        mine = [n for n in str(df.at[d, "reads"]).split(",") if n and n != "nan"]
        for k in cands[ci].rows:
            if k == d or k not in counted or out.get(k, {}).get("graph_status") != "selected":
                continue
            for n in mine:
                if n in counted[k]:
                    add.setdefault(k, {}).setdefault(n, counted[k][n])
    upd = {}
    for k, new in add.items():
        own = [n for n in str(df.at[k, "reads"]).split(",") if n and n != "nan"]
        own_set = set(own)
        new = {n: x for n, x in new.items() if n not in own_set}
        if not new:
            continue
        num = lambda c: int(df.at[k, c]) if c in df.columns and pd.notna(df.at[k, c]) else 0
        base = max(num("support"), len(own))
        hidden = base - len(own)
        ids = _ids_of(df, k)
        side = lambda h: [n for n, x in new.items() if any(jid in x for jid, _, s in ids if s == h)]
        upd[k] = {"reads": ",".join((own + list(new))[:MAX_READ_NAMES]),
                  "support": base + max(len(new) - hidden, 0),
                  "support_l": num("support_l") + max(len(side("R")) - hidden, 0),
                  "support_r": num("support_r") + max(len(side("L")) - hidden, 0)}
    return upd


def _kind(t: str) -> str:
    if t in DEL_TYPES:
        return "DEL"
    if t in ("INS", "INS_PAIR", "CLIP_R_ONLY", "CLIP_L_ONLY"):
        return "INS"
    if t in ("INV", "INV_JUNCTION"):
        return "INV"
    return t


def _near(df: pd.DataFrame, i, j, dist: int = DUP_DIST) -> bool:
    """Row j is the same event as row i written again: the same kind of operation with every junction of each
    within `dist` of a junction of the other (two placements of one deletion, two records of one insertion). A
    deletion whose reads went to an insertion at its breakpoint (M72) is not a duplicate but a wrong reading."""
    if _kind(str(df.at[i, "type"])) != _kind(str(df.at[j, "type"])):
        return False
    a, b = _row_span(df, i), _row_span(df, j)
    if a is None or b is None:
        return False
    return all(min(abs(x - y) for y in b) <= dist for x in a) and all(min(abs(x - y) for x in a) <= dist for y in b)


# ------------------------------------------------------------------------------------------------------ table
_JOB: dict = {}


def _worker_init():
    _JOB["fa"] = None
    _JOB["bam"] = None


def _handles():
    if _JOB.get("fa") is None:
        _JOB["fa"] = pysam.FastaFile(_JOB["ref"])
        _JOB["bam"] = pysam.AlignmentFile(_JOB["bam_path"])
    return _JOB["fa"], _JOB["bam"]


def _row_reads(df: pd.DataFrame, i) -> list:
    """The row's own read names (column `reads`)."""
    return [x for x in str(df.at[i, "reads"]).split(",") if x and x != "nan"]


def _tails_resolver(df: pd.DataFrame, partial: dict, bam, clen_of: dict):
    def tails_of(i) -> dict:
        t = str(df.at[i, "type"])
        contig, s, e = str(df.at[i, "contig"]), int(df.at[i, "start"]), int(df.at[i, "end"])
        if t in PAIR_TYPES:
            return _partial_tails(partial, contig, s, e, reads=_row_reads(df, i))
        if t in CLIP_TYPES:
            tail = str(df.at[i, "refine_tail"]) if "refine_tail" in df.columns and pd.notna(df.at[i, "refine_tail"]) else ""
            if len(tail) >= MIN_TAIL and tail != "nan":
                return {"R" if t == "CLIP_R_ONLY" else "L": tail}
            reads = fetch_reads(bam, contig, [s], clen_of[contig])
            return _clip_tails(reads, t, s, own=_row_reads(df, i))
        return {}
    return tails_of


def _work(chunk) -> dict:
    fa, bam = _handles()
    df = _JOB["df"]
    out = {}
    tails_of = _tails_resolver(df, _JOB["partial"], bam, _JOB["clen"])
    for comp_id, comp, cut in chunk:
        contig = str(df.at[comp[0], "contig"])
        clen = _JOB["clen"].get(contig)
        if clen is None:
            for i in comp:
                out[i] = {c: "" for c in COLUMNS}
                out[i]["graph_status"], out[i]["graph_note"] = "untested", "contig not in the reference"
            continue
        try:
            out.update(decide_component(df, comp, cut, fa, bam, contig, clen, _JOB["F"], _JOB["ins_of"], tails_of,
                                        _JOB["min_support"], comp_id, remote=_JOB.get("remote")))
        except Exception as ex:                      # one component's failure is a note, not the run's
            for i in comp:
                out[i] = {c: "" for c in COLUMNS}
                out[i]["graph_status"], out[i]["graph_note"] = "untested", f"error: {type(ex).__name__}: {ex}"[:200]
    return out


def decide_table(df: pd.DataFrame, ref_fasta: str, bam_path: str, ins_fastas=None, extra_seqs=None,
                 min_support: int = 2, threads: int = 1, reach: Optional[int] = None) -> pd.DataFrame:
    """Run the graph decision on every eligible row: the graph_* columns, refine_status graph_unsupported /
    graph_duplicate on the rows no chosen walk holds, the one-sided rewrite of the rows whose walk stands at one
    junction only (graph_status demoted), and the HAP groups of the chosen compound walks."""
    if not len(df):
        return df
    t0 = time.time()
    from .vcf_out import _seqs_from_fasta
    _, partial, _ = _seqs_from_fasta(ins_fastas) if ins_fastas else ({}, {}, {})
    fa = pysam.FastaFile(ref_fasta)
    clen = {c: fa.get_reference_length(c) for c in fa.references}
    fa.close()
    reach = reach or _reach(bam_path)
    rows = _eligible(df)
    comps = components(df, rows, reach)
    _JOB.update(dict(df=df, ref=ref_fasta, bam_path=bam_path, ins_of=_ins_resolver(df, ins_fastas, extra_seqs=extra_seqs),
                     partial=partial, min_support=min_support, clen=clen, F=reach + MARGIN))
    _worker_init()
    # the index of every row's own walk, built once before the fork (B.7, remote candidates)
    with pysam.FastaFile(ref_fasta) as fa_, pysam.AlignmentFile(bam_path) as bam_:
        _JOB["remote"] = build_allele_index(df, [i for i in rows if pre_status_of(df, i) not in NO_OWN_WALK | {MIXED}], fa_, bam_, clen,
                                            reach + MARGIN, _JOB["ins_of"], _tails_resolver(df, partial, bam_, clen))
    jobs = [(k + 1, comp, cut) for k, (comp, cut) in enumerate(comps)]
    if threads > 1 and len(jobs) > 8:
        import multiprocessing as mp
        chunks = [jobs[k::threads] for k in range(threads)]
        with mp.get_context("fork").Pool(threads, initializer=_worker_init) as pool:
            parts = pool.map(_work, chunks)
        upd = {}
        for p in parts:
            upd.update(p)
    else:
        upd = _work(jobs)
    for col in COLUMNS:
        df[col] = [upd.get(i, {}).get(col, "") for i in df.index]
    for i, o in upd.items():
        for key in ("rewrite", "fold"):
            rw = o.get(key)
            if not rw:
                continue
            for col, v in rw.items():
                if col not in df.columns:         # object dtype: a rewrite holds text (tails) and numbers (identities)
                    df[col] = pd.Series([""] * len(df), index=df.index, dtype=object)
                df.at[i, col] = v
    # the chosen compound walks are the HAP groups (M78's groups were a generator of candidates); a row the graph did
    # not judge (untested, or a component whose decision failed) keeps M78's tag. The group label is the whole
    # membership (M169): a positional member list (`hap_members`, table positions at this point) went stale as soon
    # as translocation.link_walks dropped and renumbered rows, and the VCF named records of other groups; the VCF
    # now lists the printed records sharing the label
    old_group = df[HAP_GROUP].copy() if HAP_GROUP in df.columns else pd.Series("", index=df.index)
    df[HAP_GROUP] = ""
    if "hap_members" in df.columns:
        df = df.drop(columns=["hap_members"])
    pre_status = df["refine_status"].astype(str).to_dict() if "refine_status" in df.columns else {}
    groups: dict = {}
    for i in df.index:
        g = df.at[i, "graph_group"]
        st = df.at[i, "graph_status"]
        if st == "unsupported":
            df.at[i, "refine_status"] = UNSUPPORTED
            df.at[i, "refine_note"] = _note(df, i) + "graph: no chosen walk holds this record with >= min_support exclusive reads (walk_support: every junction its own min_support, or, where the walks met, min_support distinct reads with one at every junction)" + \
                (f" ({df.at[i, 'graph_other']})" if df.at[i, "graph_other"] else "")
        elif st == "duplicate":
            df.at[i, "refine_status"] = DUPLICATE
            df.at[i, "refine_note"] = _note(df, i) + f"graph: {df.at[i, 'graph_other']}"
        if isinstance(g, str) and g and st == "selected":
            groups.setdefault((df.at[i, "graph_note"].split()[0], g), []).append(i)
    k = 0
    for key in sorted(groups, key=lambda kk: min(groups[kk])):
        # the rows a chosen compound walk holds, each reported through the compound or through its own single walk
        # (also chosen); a group needs two rows of the walk (held, or named in a held row's walk label)
        held = sorted(groups[key], key=lambda m: int(df.at[m, "start"]))
        members = sorted({int(x) for m in held for x in str(df.at[m, "graph_hap"]).replace("=", "+").split("+")
                          if x.startswith("row") for x in [x[3:]] if x.isdigit()} | set(held))
        if len(members) < 2:
            continue
        k += 1
        for m in held:
            df.at[m, HAP_GROUP] = f"H{k}"
    # a `mixed` INS / REP row (round 28, 6a: refine annotates, the graph decides, the rewrite follows the decision):
    # chosen two-sided (its own walk or a compound) -> `unique` with the anchor's note; chosen one-sided -> the demotion
    # path rewrote it already; unsupported / duplicate -> the graph's verdict stands; a row the graph could not judge
    # (untested: insert not resolvable, contig missing, a failed component) keeps the pre-item outcome, the one-sided
    # rewrite at its unique junction with the deciding read's tail
    for i in df.index:
        if pre_status.get(i) != MIXED or str(df.at[i, "type"]) not in MIXED_DEFERRED:
            continue
        st = df.at[i, "graph_status"]
        if st == "selected":
            n = df.at[i, "graph_support"]
            df.at[i, "refine_status"] = "unique"
            df.at[i, "refine_note"] = _note(df, i) + f"mixed anchor, chosen by {n} exclusive crossing reads as {df.at[i, 'graph_hap']}"
            df.at[i, "refine_tail"] = ""
        elif st not in ("demoted", "unsupported", "duplicate"):
            side = _mixed_side(df, i)
            pos = pd.to_numeric(df.at[i, "mixed_pos"], errors="coerce") if "mixed_pos" in df.columns else None
            tail = str(df.at[i, "refine_tail"]) if "refine_tail" in df.columns and pd.notna(df.at[i, "refine_tail"]) else ""
            if side and pd.notna(pos):
                rw = one_sided_rewrite(df.loc[i], side, int(pos), tail if tail != "nan" else "",
                                       f"{str(df.at[i, 'type'])} {int(df.at[i, 'start'])}-{int(df.at[i, 'end'])}: {_note(df, i)}"
                                       f"graph {st or 'not run'}: reported as the one-sided breakpoint {side} {int(pos)} with the read tail ({len(tail)} bp)")
                for col, v in rw.items():
                    if col not in df.columns:
                        df[col] = ""
                    df.at[i, col] = v
    judged = df["graph_status"].isin(("selected", "duplicate", "unsupported", "demoted"))
    for i in df.index[~judged]:
        og = old_group.get(i, "")
        df.at[i, HAP_GROUP] = og if isinstance(og, str) else ""
    vc = df["graph_status"].value_counts().to_dict()
    _JOB.pop("remote", None)
    print(f"refine: junction graph {len(comps)} components, selected {vc.get('selected', 0)} / demoted "
          f"{vc.get('demoted', 0)} / duplicate {vc.get('duplicate', 0)} / unsupported {vc.get('unsupported', 0)} / "
          f"untested {vc.get('untested', 0)}, reach {reach} bp, wall {time.time() - t0:.1f} s", file=sys.stderr)
    return df


def _note(df: pd.DataFrame, i) -> str:
    n = df.at[i, "refine_note"] if "refine_note" in df.columns else ""
    return "" if not isinstance(n, str) or n in ("", "nan") else n + "; "
