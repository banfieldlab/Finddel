"""Host-derived insertions and inversions linked from their junctions (haplotype first, 2026-10-05).

A walk is a read-reconstructed haplotype (finddel/molecules.py, finddel/extend.py); when it holds a host segment
whole, `haplotype.events_from_path` already writes the insertion it is (`host_derived`, `source`). What no walk can
hold is a segment LONGER than the reads: each of its two target junctions is then a walk of its own, and how that
walk is written depends on where the segment lies. A host segment [s, e] pasted after Y leaves

  forward    Y ~ s     and   e ~ Y+1        inverted   Y ~ e (minus strand)   and   s ~ Y+1 (minus strand)

and a junction whose far side lies DOWNSTREAM on the same strand describes as a deletion (a read [..Y][s..] with
s > Y is a "DEL" Y+1..s-1, the hostblock set's 56-696 kb false deletions), one whose far side lies upstream as a
back-jump written from both of its ends (two one-sided rows naming each other as `far_anchor`, finddel/molecules.py
`_back_jump`), one onto the minus strand as a one-sided row with a minus-strand far anchor. Each printed row that is
such a view becomes an ADJACENCY: two oriented breakends (position, side), 'L' = the molecule lies left of the
position (the last base before the jump), 'R' = it starts at the position, plus the walk's own bases between them
(a replacement's insert, a one-sided walk's material before its far block). Views of one junction fold into one
adjacency. Two adjacencies bounding one segment and meeting at the target (Y, Y+1, within junction noise: a
target-site duplication) are ONE insertion at Y whose ALT is the reference segment (reverse-complemented when
inverted) between the walks' own material, `alt_from_reference` (no read holds it whole), `source`, refine_status
`host_segment`; the minus-strand pair bounding exactly the bases between its own junctions is ONE inversion in
place (what big-events' inversion rules and the INV_JUNCTION promotion did by signal kind until 2026-10-05).

`link_walks` runs in refine AFTER the junction graph, on the rows the VCF would print: the graph judged each
junction on its own reads (shuai: "每个 junction 各要自己的证据"); the linker adds no evidence, only the geometry
two read-verified junctions share. A molecule anchored in host at neither end (a FOREIGN walk) names no far anchor
and is never linked (susan 1798_L, H6: a read [foreign][copy A][host 1-1400][foreign] made a 406 kb paste by
adjacency geometry when the adjacencies were read off raw signals).

Source verdict, over every host-derived insertion (spanning or linked): a printed DEL over the source [s, e]
(within junction noise) is its excision, the event a TRANSLOCATION (EVENT shared, `tra_phased` = reads carrying
both); otherwise a DISPERSED_DUP with `source_ref_reads` (reads carrying the reference order across the source's
ends, information only). A target adjacent to its source is a tandem duplication: no svclass. Two loci farther apart
than a read cannot be phased, so a far translocation is linked by geometry over read-verified junctions (a stated
limit, DESIGN.md "Haplotype first").
"""
from __future__ import annotations

import re
import sys
from typing import Optional

import pandas as pd

from . import platform
from .molecules import MAX_READ_NAMES
from .signals import REP_MIN

TOL = REP_MIN                # junction noise: a target-site duplication shifts one target junction by up to this
ALLELE_IDENTITY = 0.98       # big-events' allele bar (`--allele-identity` default): two materials of one element
EVENT_COLS = ("event_id", "svclass", "source", "source_strand", "alt_from_reference", "tra_phased", "source_ref_reads")
DEL_TYPES = ("BIG_CIGAR_DEL", "BIG_SPLIT_DEL", "DEL")
NOT_PRINTED = ("repeat", "mixed", "graph_unsupported", "graph_duplicate")
_RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")
_PIECE = re.compile(r"^(?:ref|rep|div):(.+):(\d+)-(\d+):([+-])$")


def _rc(s: str) -> str:
    return s.translate(_RC)[::-1]


def _names(reads) -> set:
    return {x for x in str(reads).split(",") if x} if isinstance(reads, str) else set()


def parse_anchor(v) -> Optional[tuple]:
    """'contig:r_st-r_en:+' -> (contig, r_st, r_en, strand), else None."""
    if not isinstance(v, str) or not v:
        return None
    m = re.match(r"^(.+):(\d+)-(\d+):([+-])$", v)
    return (m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)) if m else None


def _piece_len(p: str) -> int:
    if p.startswith("novel:"):
        return int(p.split(":")[1])
    m = _PIECE.match(p)
    return int(m.group(3)) - int(m.group(2)) + 1 if m else 0


def _extras_len(path) -> int:
    """A one-sided walk's own bases between its host piece and its far block: the pieces between the outermost two of
    the path string (`haplotype.Path.to_string`); 0 for a path of fewer than three pieces."""
    if not isinstance(path, str) or "|" not in path:
        return 0
    pcs = path.split("|")
    return sum(_piece_len(p) for p in pcs[1:-1])


def alt_from_reference(fa, r) -> Optional[str]:
    """The ALT of a linked host-derived insertion (`alt_from_reference`): the source segment of the reference,
    reverse-complemented on the minus strand, between the walks' own material (`alt_extras` = 'before|after')."""
    if str(r.get("alt_from_reference", "")) not in ("1", "1.0", "True"):
        return None
    src = parse_anchor(str(r.get("source", "")).split(";")[0])
    if src is None:
        return None
    seg = fa.fetch(src[0], src[1] - 1, src[2]).upper()
    ex = str(r.get("alt_extras", "") or "")
    before, after = (ex.split("|", 1) + [""])[:2] if ex and ex != "nan" else ("", "")
    return before + (seg if src[3] == "+" else _rc(seg)) + after


def _source_ref_reads(bam, contig: str, s: int, e: int, flank: int = 200) -> str:
    """Primary reads carrying the reference order across the source's two ends (information only); `bam` an open
    pysam.AlignmentFile or None."""
    if bam is None:
        return ""
    counts = []
    for p in (s, e):
        lo, hi = max(0, p - 1 - flank), p + flank
        n = 0
        for aln in bam.fetch(contig, lo, hi):
            if aln.is_secondary or aln.is_supplementary or aln.is_unmapped:
                continue
            if aln.reference_start > lo or aln.reference_end < hi:
                continue
            blocks = aln.get_blocks()
            gaps = [(b2[0] - b1[1]) for b1, b2 in zip(blocks, blocks[1:]) if lo <= b1[1] <= hi]
            if all(g < REP_MIN for g in gaps):
                n += 1
        counts.append(n)
    return f"{counts[0]},{counts[1]}"


def printed(df: pd.DataFrame) -> pd.Series:
    """The rows the VCF prints: no refine verdict that drops a row, no graph verdict that drops it."""
    ok = pd.Series(True, index=df.index)
    if "refine_status" in df.columns:
        ok &= ~df["refine_status"].astype(str).isin(NOT_PRINTED)
    if "graph_status" in df.columns:
        ok &= ~df["graph_status"].astype(str).isin(("duplicate", "unsupported"))
    return ok


class Adjacency:
    """One junction of a molecule: two oriented breakends, the walk's own bases between them read from breakend
    `frm`, and the table rows that are views of it."""

    def __init__(self, contig: str, b1: tuple, b2: tuple, frm: tuple, mat: str, row, reads: set, n_mat: Optional[int] = None):
        self.contig, self.be, self.frm, self.mat = contig, (b1, b2), frm, mat
        self.rows, self.reads = [row], set(reads)
        self.n_mat = len(mat) if n_mat is None else n_mat      # the walk's own bases between the breakends (path length)

    def same(self, other, tol: int) -> bool:
        if self.contig != other.contig:
            return False
        a, b = self.be, other.be
        near = lambda x, y: x[1] == y[1] and abs(x[0] - y[0]) <= tol
        return (near(a[0], b[0]) and near(a[1], b[1])) or (near(a[0], b[1]) and near(a[1], b[0]))

    def material_from(self, be: tuple) -> str:
        """The walk's own bases between the breakends, read from breakend `be` (the other direction reversed)."""
        if not self.mat:
            return ""
        return self.mat if (be[1] == self.frm[1] and abs(be[0] - self.frm[0]) <= TOL) else _rc(self.mat)


def _adjacency(df: pd.DataFrame, i, tail_of, alt_of, need_material: bool = True) -> Optional[Adjacency]:
    """The junction a printed row is a view of, or None: a one-sided walk whose tail runs into a placed block of its
    own contig (CLIP_R_ONLY [..j][far]: (j, L) ~ the far block's near end; CLIP_L_ONLY [far][j..]: the far block's
    near end ~ (j, R)), or a deletion / replacement ((start - 1, L) ~ (end + 1, R), the replacement's insert as its
    material). A one-sided walk whose own material the seeds FASTA does not hold names no adjacency (its ALT would
    lose bases)."""
    t, c = str(df.at[i, "type"]), str(df.at[i, "contig"])
    reads = _names(df.at[i, "reads"])
    if t in ("CLIP_R_ONLY", "CLIP_L_ONLY"):
        # the junction is between the host piece and the NEAREST placed block of this contig beyond it (a read that
        # crosses a nearby deletion before the paste junction names the far block of that deletion as its outermost
        # piece: hostblock_s1 433027, [486008-488673][498466-499549][433027..]); the pieces between are the walk's own
        # material
        path = df.at[i, "path"]
        if not isinstance(path, str) or "|" not in path:
            return None
        pcs = path.split("|")
        side = "R" if t == "CLIP_R_ONLY" else "L"
        order = pcs[1:] if side == "R" else pcs[:-1][::-1]
        xlen, far = 0, None
        for pc in order:
            m = _PIECE.match(pc)
            if pc.startswith("ref:") and m and m.group(1) == c:
                far = (m.group(1), int(m.group(2)), int(m.group(3)), m.group(4))
                break
            xlen += _piece_len(pc)
        if far is None:
            return None
        j = int(df.at[i, "start"])
        tail = tail_of(i, side) if xlen and need_material else ""
        if xlen and len(tail) < xlen:
            if need_material:
                return None
            tail = ""
        if side == "R":
            fb = (far[1], "R") if far[3] == "+" else (far[2], "L")
            return Adjacency(c, (j, "L"), fb, (j, "L"), tail[:xlen], i, reads, n_mat=xlen)
        fb = (far[2], "L") if far[3] == "+" else (far[1], "R")
        return Adjacency(c, fb, (j, "R"), fb, tail[len(tail) - xlen:] if xlen else "", i, reads, n_mat=xlen)
    if t in DEL_TYPES + ("REP",):
        st, en = int(df.at[i, "start"]), int(df.at[i, "end"])
        mat = alt_of(i) if t == "REP" else ""
        if mat is None:
            if need_material:
                return None
            mat = ""
        n_ins = pd.to_numeric(df.at[i, "ins_size"], errors="coerce") if "ins_size" in df.columns else None
        n_mat = len(mat) if mat or t != "REP" or n_ins is None or pd.isna(n_ins) else int(n_ins)
        return Adjacency(c, (st - 1, "L"), (en + 1, "R"), (st - 1, "L"), mat, i, reads, n_mat=n_mat)
    return None


def _links(A: Adjacency, B: Adjacency, tol: int):
    """What two junctions name together: ("INS", Y, s, e, strand, A's material, B's material) for a host segment
    [s, e] pasted after Y (forward: Y ~ s and e ~ Y+1; inverted: Y ~ e and s ~ Y+1, both on the minus strand),
    ("INV", s, e) for [s, e] inverted in place, else None. Both orders of each junction's breakends are tried; a
    segment holds at least REP_MIN bases and lies away from the target."""
    if A.contig != B.contig:
        return None
    a1, a2 = A.be
    b1, b2 = B.be
    for (p, q) in ((a1, a2), (a2, a1)):
        for (u, v) in ((b1, b2), (b2, b1)):
            if p[1] == "L" and q[1] == "R" and u[1] == "L" and v[1] == "R":
                Y, s, e, Y2 = p[0], q[0], u[0], v[0]
                if e - s + 1 >= REP_MIN and abs(Y2 - (Y + 1)) <= tol and not (s - tol <= Y <= e + tol):
                    return ("INS", Y, s, e, "+", A.material_from(p), B.material_from(u))
            if p[1] == "L" and q[1] == "L" and u[1] == "R" and v[1] == "R":
                Y, e, s, Y2 = p[0], q[0], u[0], v[0]
                if e - s + 1 < REP_MIN:
                    continue
                if abs(s - (Y + 1)) <= tol and abs(Y2 - (e + 1)) <= tol:
                    return ("INV", Y + 1, Y2 - 1)
                if abs(Y2 - (Y + 1)) <= tol and not (s - tol <= Y <= e + tol):
                    return ("INS", Y, s, e, "-", A.material_from(p), B.material_from(u))
    return None


def _min_identity(df: pd.DataFrame, rows) -> Optional[float]:
    """The lowest median read identity of the rows (the reads' noise the material comparison allows), None unknown."""
    if "id_median" not in df.columns:
        return None
    v = pd.to_numeric(pd.Series([df.at[i, "id_median"] for i in rows]), errors="coerce").dropna()
    return float(v.min()) if len(v) else None


def _same_material(mat: str, ins_seq: Optional[str], read_identity: Optional[float] = None) -> bool:
    """Does a walk's own material (its bases between the insertion's two host ends, read forward) spell an insertion's
    ALT? By the one verdict that compares the consensus materials of read-separated alleles
    (`bridge.same_material`: two reads' noise, never laxer than the allele bar), plus junction noise (a TSD or
    homology moves up to TOL bases between flank and insert). A walk whose material is unknown, or an insertion
    without a sequence, is no evidence of one material: no fold (D7 review, 2026-10-08: the length alone folded a
    same-length allele of other sequence)."""
    if not mat or not ins_seq:
        return False
    from .bridge import same_material
    return same_material(mat, ins_seq, read_identity, ALLELE_IDENTITY, slack=TOL)


def _view_side(df: pd.DataFrame, i, a: Optional[Adjacency], Y: int, hit: list, tol: int) -> str:
    """Which of the insertion's two junctions a folded view's reads cross: 'l' = its left junction (Y, L) (the table's
    support_l, the reads clipped on their right there), 'r' = its right junction (Y+1, R) (support_r), '' = neither
    (an internal junction of the insert seen at the source block's ends). A one-sided walk from Y to Y + 1 names both
    breakends; its reads cross the junction its own clips sit at (CLIP_R_ONLY at Y: left, CLIP_L_ONLY at Y + 1: right)."""
    if hit:
        return "l" if hit[0] == 0 else "r"
    if a is None:
        return ""
    near = lambda x, y: x[1] == y[1] and abs(x[0] - y[0]) <= tol
    left, right = any(near(b, (Y, "L")) for b in a.be), any(near(b, (Y + 1, "R")) for b in a.be)
    if left and right:
        t = str(df.at[i, "type"])
        return "l" if t == "CLIP_R_ONLY" else "r" if t == "CLIP_L_ONLY" else ""
    return "l" if left else "r" if right else ""


def _fold_reads(df: pd.DataFrame, k, names: set, side: str) -> None:
    """A folded view's reads join insertion k's record (M117): the list takes the names, and every count grows by the
    names the merged list proves NEW - a list capped at MAX_READ_NAMES hides support - len(list) of the row's reads,
    which a folded name may be (graph.fold_reads, the one convention for folding a row's reads into another's).
    `side` 'l' / 'r' names the junction the view's reads cross (support_l / support_r), '' neither. The identity
    statistics stay the insertion's own (the table holds no per-read identity)."""
    own = [x for x in str(df.at[k, "reads"]).split(",") if x and x != "nan"]
    own_set = set(own)
    new = sorted(x for x in names if x and x != "nan" and x not in own_set)
    if not new:
        return
    num = lambda col: int(pd.to_numeric(df.at[k, col], errors="coerce")) \
        if col in df.columns and pd.notna(pd.to_numeric(df.at[k, col], errors="coerce")) else 0
    base = max(num("support"), len(own))
    hidden = base - len(own)
    gain = max(len(new) - hidden, 0)
    df.at[k, "reads"] = ",".join((own + new)[:MAX_READ_NAMES])
    df.at[k, "support"] = base + gain
    if side == "l" and "support_l" in df.columns:
        df.at[k, "support_l"] = num("support_l") + gain
    if side == "r" and "support_r" in df.columns:
        df.at[k, "support_r"] = num("support_r") + gain


def _insertion_alt(df: pd.DataFrame, k, alt_of, fa) -> Optional[str]:
    """Insertion k's ALT: the record's (`alt_of`) or, for a host-derived insertion written from the reference, its
    source segment (reverse-complemented on the minus strand); None when neither is known."""
    alt = alt_of(k)
    if alt:
        return alt.upper()
    c = str(df.at[k, "contig"])
    src = parse_anchor(str(df.at[k, "source"]).split(";")[0])
    if src is None or src[0] != c or fa is None:
        return None
    seg = fa.fetch(c, src[1] - 1, src[2]).upper()
    return seg if src[3] == "+" else _rc(seg)


def _row_read_seqs(names: set, bam, contig: str, loci, pool=None, window: int = 20000) -> dict:
    """The sequences of the named reads: their primary alignments in the BAM within `window` of each of `loci` (a
    primary holds the whole read, in reference orientation), else the read pool (`pool.get`)."""
    from .haplotype import _window_seq
    seqs = {}
    if bam is not None:
        for p in loci:
            try:
                it = bam.fetch(contig, max(0, p - window), p + window)
            except ValueError:
                continue
            for aln in it:
                n = aln.query_name
                if n in names and n not in seqs and not aln.is_secondary and not aln.is_supplementary and aln.query_sequence:
                    seqs[n] = _window_seq(aln)      # ont: with the read's confident-base mask (hifi: the plain sequence)
    if pool is not None:
        for n in sorted(set(names) - set(seqs)):
            try:
                q = pool.get(n) if isinstance(pool, dict) else pool.get([n]).get(n)
            except (KeyError, ValueError, AttributeError, TypeError):
                q = None
            if q:
                seqs[n] = q.upper()
    return seqs


def _reads_on_insertion(df: pd.DataFrame, i, k, alt_of, fa, bam, pool=None) -> Optional[tuple]:
    """M217: row i's reads against insertion k's molecule (host ..Y + ALT + host Y+1.., MOLECULE_FLANK bases of host
    each side), end to end (`haplotype.reads_on_molecule`; a replacement's reads are tested when they hold its insert).
    Returns (fitting {name: placement}, tested names, the left junction's and the right junction's index in the
    molecule), or None when nothing can be tested (no reference, no ALT)."""
    from .haplotype import MOLECULE_FLANK, reads_on_molecule
    if fa is None:
        return None
    alt = _insertion_alt(df, k, alt_of, fa)
    if not alt:
        return None
    c, Y = str(df.at[k, "contig"]), int(df.at[k, "start"])
    left = fa.fetch(c, max(0, Y - MOLECULE_FLANK), Y).upper()
    right = fa.fetch(c, Y, Y + MOLECULE_FLANK).upper()
    names = _names(df.at[i, "reads"])
    st, en = int(df.at[i, "start"]), int(df.at[i, "end"])
    seqs = _row_read_seqs(names, bam, c, (st - 1, en + 1, Y), pool)
    mat = alt_of(i) if str(df.at[i, "type"]) == "REP" else None
    fit, tested = reads_on_molecule(seqs, left + alt + right, (mat,) if mat else ())
    return fit, tested, len(left), len(left) + len(alt)


def _reads_cross(df: pd.DataFrame, k, names: set, side: str, alt_of, fa, bam, flank: int = 2000,
                 edge: int = 20) -> Optional[tuple]:
    """Ladder D3: which of `names` are reads of insertion k's junction on its haplotype (ref ..Y | ALT | Y+1.. ref):
    `side` 'l' the left junction (Y | ALT), 'r' the right one (ALT | Y+1), '' either. A read is the junction's when it
    crosses it by the project's one crossing test (`haplotype.crosses`: MARGIN placed bases each side, fewer than
    LARGE indel bases there), or, a read that BEGINS (right junction) / ENDS (left junction) inside the ALT and cannot
    hold MARGIN bases of it, when its whole clip fits the allele's end, aligned end to end from its first / to its
    last base (within `edge` unaligned bases) and MARGIN bases into the host beyond: the same evidence as a crossing
    for every base the read has (hostblock s2 408469: two carriers whose 73 bp tails are the insertion's last 73
    bases). The reads' own sequences come from the BAM (primary alignments near Y). The ALT is the record's
    (`alt_of`) or, for a host-derived insertion written from the reference, its source segment. Returns (the
    junction's names, names the BAM holds), or None when nothing can be tested (no BAM, no ALT, none of the reads)."""
    if bam is None or fa is None or not names:
        return None
    import mappy
    from .haplotype import crosses, MARGIN
    c, Y = str(df.at[k, "contig"]), int(df.at[k, "start"])
    alt = _insertion_alt(df, k, alt_of, fa)
    if not alt:
        return None
    left = fa.fetch(c, max(0, Y - flank), Y).upper()
    right = fa.fetch(c, Y, Y + flank).upper()
    hap = left + alt.upper() + right
    seqs = {}
    try:
        it = bam.fetch(c, max(0, Y - 20000), Y + 20000)
    except ValueError:
        return None
    for aln in it:
        if aln.query_name in names and not aln.is_secondary and not aln.is_supplementary and aln.query_sequence:
            seqs[aln.query_name] = aln.query_sequence.upper()
    if not seqs:
        return None
    idx = mappy.Aligner(seq=hap, preset=platform.active().map_preset, n_threads=1)
    ml, mr = len(left), len(left) + len(alt)
    hit = set()
    for n, q in seqs.items():
        for h in idx.map(q):
            if h.strand != 1 or not h.is_primary:
                continue
            ok = False
            if side in ("l", ""):
                ok |= crosses(h.r_st, h.r_en, h.cigar_str, ml)
                ok |= (ml < h.r_en < ml + MARGIN and len(q) - h.q_en <= edge
                       and crosses(h.r_st, h.r_en, h.cigar_str, ml, margin_r=h.r_en - ml))
            if side in ("r", ""):
                ok |= crosses(h.r_st, h.r_en, h.cigar_str, mr)
                ok |= (mr - MARGIN < h.r_st < mr and h.q_st <= edge
                       and crosses(h.r_st, h.r_en, h.cigar_str, mr, margin=mr - h.r_st))
            if ok:
                hit.add(n)
                break
    return hit, set(seqs)


def _fold_junction_views(df: pd.DataFrame, tail_of, alt_of, tol: int, fa=None, bam=None, pool=None) -> tuple:
    """Rows that are views of a printed host-derived insertion's own target junctions: a junction written from its
    other end (the back-jump's twin one-sided row), a forward far side written as a deletion (the spanned insertion's
    [..e][Y+1..] reads a "DEL" e+1..Y, hostblock_s1-3's 67-804 kb false deletions beside their correct insertion), and
    a one-sided row at the source block's own ends whose reads are mostly the insertion's (an internal junction of
    the insert, [block][element], seen at the block's copy). One molecule, one record: the view's reads join the
    insertion's list, the view leaves (what the translocation pass did by position until 2026-10-05, here by junction
    identity and by reads). The view's reads are the record's evidence (M117, graph.fold_reads' rule, `_fold_reads`):
    the insertion's support grows by the names the merged list proves new, at the junction the view is of.

    A one-sided row that shares only ONE breakend with the insertion, by position, and whose reads are not mostly the
    insertion's, is a view only when its reads say so (ladder D3, 2026-10-09): a strict majority of the reads the BAM
    holds cross the insertion's junction on its haplotype (`_reads_cross`, `haplotype.crosses`). stress_near s2
    739173: a demoted 78 kb self re-entry walk of foreign-genome reads clipped at 739174 = Y + 1 was folded into the
    779 bp host-derived INS at 739173 by that one coincident base; none of its 8 reads crosses the insertion's right
    junction (their clips are 415-779 edits from its material), and SUPPORT grew 20 -> 28. Without a BAM a single
    coincident breakend decides nothing: the row keeps its reads.

    M217 (2026-12-05): a complete row sharing ONE breakend with an insertion is still that insertion's view when it has
    no read of its own: every read of it the BAM (or the pool) gives, among those holding its insert, lies on the
    insertion's molecule end to end (`_reads_on_insertion`, `haplotype.reads_on_molecule`). An insert holding a copy
    of a host block S followed by K more bases makes such a row from its own reads (S aligned at the block's host end
    L, K, the target flank: a "REP" L+1..Y of K; sau SRR19519921_1_C REP 81676-2536887 beside the 15.6 kb INS at
    2536887, 27 of 27 reads on the insertion's molecule). M180's REP beside an INS of the same insert keeps both: its
    left-junction reads hold host the insertion's molecule does not."""
    from .haplotype import crosses
    ok = printed(df)
    events = []
    for k in df.index[ok]:
        if str(df.at[k, "type"]) not in ("INS", "INS_PAIR"):
            continue
        c, Y = str(df.at[k, "contig"]), int(df.at[k, "start"])
        js = []
        src = parse_anchor(str(df.at[k, "source"]).split(";")[0]) if str(df.at[k, "host_derived"]) in ("1", "1.0", "True") else None
        if src is not None and src[0] == c:
            _, s, e, strand = src
            js = ([Adjacency(c, (Y, "L"), (s, "R"), (Y, "L"), "", k, set()), Adjacency(c, (e, "L"), (Y + 1, "R"), (e, "L"), "", k, set())]
                  if strand == "+" else
                  [Adjacency(c, (Y, "L"), (e, "L"), (Y, "L"), "", k, set()), Adjacency(c, (s, "R"), (Y + 1, "R"), (s, "R"), "", k, set())])
        events.append((k, c, Y, src, js, _names(df.at[k, "reads"])))
    drop, n = set(), 0
    near = lambda x, y: x[1] == y[1] and abs(x[0] - y[0]) <= tol
    for i in df.index[ok]:
        t = str(df.at[i, "type"])
        if t not in ("CLIP_R_ONLY", "CLIP_L_ONLY") + DEL_TYPES + ("REP",):
            continue
        # M180 (2026-11-04): a complete two-junction row the graph SELECTED stands on >= min_support exclusive reads at
        # each of its junctions (graph.walk_support). It is a view of an insertion only when EVERY breakend it has is
        # one of that insertion's junctions (the spanned insertion's far sides read as a DEL e+1..Y: both breakends are
        # the insertion's); a breakend the insertion does not hold is a junction of its own and the row is a second
        # molecule, however many of its reads the insertion's list also holds (the reads crossing the junction two
        # alleles share count for both since the physical-junction rule, so `mostly` is true for a replacement beside
        # an insertion carrying the same insert: the overlap grid's REP 286466-288465 beside INS 288465, selected by
        # the graph with 15 reads and folded here on its one coincident breakend). One-sided rows keep the reads' test.
        complete = t in DEL_TYPES + ("REP",) and "graph_status" in df.columns and str(df.at[i, "graph_status"]) == "selected"
        a = _adjacency(df, i, tail_of, alt_of, need_material=False)
        rd = _names(df.at[i, "reads"])
        for k, c, Y, src, js, er in events:
            if k == i or k in drop or str(df.at[i, "contig"]) != c:
                continue
            # a host-derived insertion's two target junctions, by identity (js[0] its left junction, js[1] its right)
            hit = [n for n, j in enumerate(js) if a is not None and a.same(j, tol)]
            view = bool(hit)
            mostly = bool(rd) and 2 * len(rd & er) >= len(rd)
            if not view and a is None and t in ("CLIP_R_ONLY", "CLIP_L_ONLY"):
                # D3, third part (hostblock s2 408469, 2026-10-10): a one-sided row whose tail names no placed block
                # (`_adjacency` None: a short clip of novel bases, 73 bp here) at the insertion's own breakend never
                # reached the reads' test above, so the two carriers whose 73 bp clips are the ALT's last 73 bases
                # printed as a 2-read BND beside the 81-read INS in every arm. Position gates, the reads decide: its
                # reads are mostly the insertion's, or they cross its junction / fit its allele end to end
                sd = "l" if t == "CLIP_R_ONLY" else "r"
                if abs(int(df.at[i, "start"]) - (Y if sd == "l" else Y + 1)) <= tol:
                    if mostly:
                        view = True
                    else:
                        cr = _reads_cross(df, k, rd, sd, alt_of, fa, bam)
                        view = cr is not None and 2 * len(cr[0]) > len(cr[1])
                    if view:
                        hit = [0 if sd == "l" else 1]
            # any insertion's own junction (Y, L) / (Y+1, R) written from its far end, or a one-sided row at the
            # source block's ends, when its reads are mostly the insertion's
            if not view and a is not None and (mostly or t in ("CLIP_R_ONLY", "CLIP_L_ONLY")):
                # a one-sided row naming the insertion's junction exactly is that junction seen from its far end (the
                # back-jump's twin: its reads are the block-side reads, not the clip reads at Y); a deletion-shaped row
                # also needs the reads (a true deletion may end beside an insertion)
                own = [near(b, (Y, "L")) or near(b, (Y + 1, "R")) for b in a.be]
                view = all(own) if complete else any(own)
                # a walk from host Y to host Y + 1 with bases of its own between them is an insertion AT the site,
                # and it is this insertion only when those bases are this insertion's: mins e_5k_8k_af4_1 (2026-10-07),
                # the 8 kb allele of a 5 kb + 8 kb site, demoted to its one verified junction, named (269131, L) ~
                # (269132, R) with 8,000 bases between and was folded into the 5 kb record by position, its 3 reads
                # added to the 5 kb insertion and the 8 kb breakpoint gone from the VCF
                if view and {b[1] for b in a.be} == {"L", "R"} and \
                        any(near(b, (Y, "L")) for b in a.be) and any(near(b, (Y + 1, "R")) for b in a.be):
                    am = _adjacency(df, i, tail_of, alt_of, need_material=True) if a.n_mat > 0 else None
                    view = _same_material(am.material_from((Y, "L")) if am is not None else "", alt_of(k),
                                          _min_identity(df, (i, k)))
                elif view and not mostly:
                    # ladder D3: one coincident breakend is a position, not evidence; the reads decide
                    cr = _reads_cross(df, k, rd, _view_side(df, i, a, Y, [], tol), alt_of, fa, bam)
                    view = cr is not None and 2 * len(cr[0]) > len(cr[1])
            # M217: a complete row with ONE breakend of the insertion's is a junction INSIDE the insertion's molecule
            # when it has no read of its own (every tested read lies on the molecule end to end); M180's rule above
            # stays for every row whose reads leave the molecule
            m217 = None
            if not view and complete and a is not None:
                own1 = [near(b, (Y, "L")) or near(b, (Y + 1, "R")) for b in a.be]
                if any(own1) and not all(own1):
                    m217 = _reads_on_insertion(df, i, k, alt_of, fa, bam, pool)
                    view = m217 is not None and bool(m217[1]) and set(m217[0]) == m217[1]
            if not view and mostly and src is not None and t in ("CLIP_R_ONLY", "CLIP_L_ONLY"):
                p = int(df.at[i, "start"])
                view = abs(p - src[1]) <= tol or abs(p - src[2]) <= tol
            if view:
                sd = _view_side(df, i, a, Y, hit, tol)
                if m217 is not None:
                    # the reads crossing the shared junction count there; the rest (the insert's inner reads, reads
                    # nothing could test) join the record's support only
                    jx = m217[2] if sd == "l" else m217[3]
                    cr_ = {x for x, p in m217[0].items() if sd and crosses(p[0], p[1], p[2], jx)}
                    _fold_reads(df, k, cr_, sd)
                    _fold_reads(df, k, rd - cr_, "")
                else:
                    _fold_reads(df, k, rd, sd)
                drop.add(i); n += 1
                break
    if drop:
        df = df.drop(index=sorted(drop)).reset_index(drop=True)
    return df, n


def _material_junctions(df: pd.DataFrame, ok: pd.Series, adjs: list, tail_of, ref_fasta: str, tol: int,
                        ref_index=None, pool=None) -> list:
    """Junctions written by two one-sided walks whose material is ONE (M95): a walk leaving the host at j1 into
    material (CLIP_R_ONLY [..j1][T1]) and one returning to the host at j2 from material (CLIP_L_ONLY [T2][j2..]) whose
    tails overlap (`bridge.bridge_tails`: a suffix of T1 is a prefix of T2 at the allele bar) are one junction
    (j1, L) ~ (j2, R) with the joined material between: the two halves of one molecule's material seen from its two
    host ends. Their walks have no placed block of this contig behind the material, so `_adjacency` names no junction
    for either, and a host-derived insertion whose block is longer than the reads and whose material beyond the block
    is novel (hostblock_s3 710290: [1029926-1038659][novel 1503] inserted at 710290) kept only its block junction,
    written as a 320 kb "DEL" 710291-1029925 (the far side downstream), beside two one-sided rows at 1038659 and 710291
    whose tails share 1,001 bp of the novel part. An overlap lying inside sequence the assembly carries twice or more
    is no evidence of one molecule (M26 / round 14, the bridging rule: two copies of one element share it), tested
    like every other meeting of two walks with `pool.overlap_is_shared` (M145 in read form, 2026-11-04: the pool's
    reads carrying the overlap in another context, wherever the element's copies are; before, the whole --ref's copy
    count; round 28 item 4: this join alone had tested the analysed contig only, so an element absent from the
    contig and present on other contigs closed it). Only a pair that would complete a link (`_links` with a junction
    already named) is tested. `pool` = the read pool (None: no reads, nothing refused)."""
    rr = [i for i in df.index[ok] if str(df.at[i, "type"]) == "CLIP_R_ONLY"]
    ll = [i for i in df.index[ok] if str(df.at[i, "type"]) == "CLIP_L_ONLY"]
    if not rr or not ll or not adjs:
        return []
    out, used = [], set()
    from .bridge import bridge_tails
    from .pool import overlap_is_shared
    import pysam
    fa = pysam.FastaFile(ref_fasta)
    if ref_index is None:
        from .pair import RefIndex
        ref_index = RefIndex(ref_fasta)
    for i in rr:
        c = str(df.at[i, "contig"])
        if _adjacency(df, i, lambda *a: "", lambda *a: None, need_material=False) is not None:
            continue                                  # its walk names a placed block: an adjacency of its own
        j1 = int(df.at[i, "start"])
        for k in ll:
            if k in used or str(df.at[k, "contig"]) != c or abs(int(df.at[k, "start"]) - j1) <= tol:
                continue                              # the same site: an insertion, the extension's to bridge
            if _adjacency(df, k, lambda *a: "", lambda *a: None, need_material=False) is not None:
                continue
            j2 = int(df.at[k, "start"])
            probe = Adjacency(c, (j1, "L"), (j2, "R"), (j1, "L"), "", i, set())
            if not any(_links(x, probe, tol) or _links(probe, x, tol) for x in adjs):
                continue
            t1, t2 = tail_of(i, "R"), tail_of(k, "L")
            if len(t1) < REP_MIN or len(t2) < REP_MIN:
                continue
            br = bridge_tails({"r": t1}, {"l": t2}, min_identity=ALLELE_IDENTITY)
            if br is None:
                continue
            # host flanks: before the R clip at j1, from the L clip's first aligned base j2
            fl, fr = fa.fetch(c, max(0, j1 - 2000), j1), fa.fetch(c, j2 - 1, j2 - 1 + 2000)
            if ref_index.seq_is_shared(br.overlap_seq) or overlap_is_shared(pool, br.seq, br.r_start, br.r_start + br.overlap, fl, fr):
                continue
            a = Adjacency(c, (j1, "L"), (j2, "R"), (j1, "L"), br.seq, i, _names(df.at[i, "reads"]) | _names(df.at[k, "reads"]))
            a.rows.append(k)
            out.append(a); used.add(k)
            break
    return out


def link_walks(df: pd.DataFrame, ref_fasta: str, min_support: int = 2, bam_path: Optional[str] = None,
               ins_fastas=None, tol: int = TOL, log=None, ref_index=None, pool=None) -> pd.DataFrame:
    """Join two printed junctions that bound one host segment (module docstring), then give every host-derived
    insertion its source verdict. Returns the table with the linked rows replaced."""
    log = log or (lambda m: print(m, file=sys.stderr))
    if not len(df):
        return df
    df = df.copy()
    for col in EVENT_COLS + ("far_anchor", "path", "host_derived", "alt_extras", "source", "alt_seq"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].astype(object).where(df[col].notna(), "")
    import pysam
    fa = pysam.FastaFile(ref_fasta)
    from .vcf_out import _seqs_from_fasta, _seq_id
    _, partial, by_hash = _seqs_from_fasta(ins_fastas) if ins_fastas else ({}, {}, {})

    def tail_of(i, side) -> str:
        c, p = str(df.at[i, "contig"]), int(df.at[i, "start"])
        from .vcf_out import owned_partials
        recs = [x for x in owned_partials(partial, c, (p,), [x for x in str(df.at[i, "reads"]).split(",") if x and x != "nan"], tol=0)
                if x[1] == side]
        return max((x[3] for x in recs), key=len) if recs else ""

    def alt_of(i) -> Optional[str]:
        v = str(df.at[i, "alt_seq"])
        return by_hash.get(v) if v else None

    bam = None
    if bam_path:
        try:
            bam = pysam.AlignmentFile(bam_path)
        except (OSError, ValueError):
            bam = None
    # the views of an insertion the walks already hold whole (a spanned host-derived insertion's two junctions) are
    # that insertion's, never material for a second one
    df, n_pre = _fold_junction_views(df, tail_of, alt_of, tol, fa=fa, bam=bam, pool=pool)
    ok = printed(df)
    adjs: list = []
    for i in df.index[ok]:
        a = _adjacency(df, i, tail_of, alt_of)
        if a is None:
            continue
        twin = next((b for b in adjs if b.same(a, tol)), None)
        if twin is None:
            adjs.append(a)
        else:                                      # the same junction written from its other end
            twin.rows.append(i); twin.reads |= a.reads
            if not twin.mat and a.mat:
                twin.mat, twin.frm = a.mat, a.frm
    adjs += _material_junctions(df, ok, adjs, tail_of, ref_fasta, tol, ref_index=ref_index, pool=pool)
    cands = []
    for x in range(len(adjs)):
        for y in range(len(adjs)):
            if x != y:
                g = _links(adjs[x], adjs[y], tol)
                if g is not None:
                    d = abs(adjs[y].be[1][0] - adjs[x].be[0][0] - 1) if g[0] == "INS" else 0
                    seg = (g[3] - g[2] + 1) if g[0] == "INS" else (g[2] - g[1] + 1)
                    cands.append((d, seg, -len(adjs[x].reads | adjs[y].reads), x, y, g))
    # a cut-and-paste leaves three junctions and two readings (the segment moved one way or the spacer between source
    # and target the other, M75): the reading moving fewer bases is written, its third junction the source excision
    used, new_rows, drop = set(), [], []
    n_ins = n_inv = 0
    for _, _, _, x, y, g in sorted(cands, key=lambda t: (t[0], t[1], t[2])):
        if x in used or y in used:
            continue
        used.update((x, y))
        A, B = adjs[x], adjs[y]
        rows_ = A.rows + B.rows
        c = A.contig
        reads = list(dict.fromkeys(r for k in rows_ for r in str(df.at[k, "reads"]).split(",") if r))
        row = {col: df.at[rows_[0], col] for col in df.columns}
        sa, sb = len(A.reads), len(B.reads)
        kinds = "+".join(sorted({str(df.at[k, "type"]) for k in rows_}))
        row.update(reads=",".join(reads[:50]), support=len(set(reads)), support_l=sa, support_r=sb, far_anchor="",
                   path=" || ".join(str(df.at[k, "path"]) for k in rows_))
        if "refine_tail" in df.columns:
            row["refine_tail"] = ""
        if "graph_status" in df.columns:
            row["graph_status"] = "selected"
        if g[0] == "INV":
            s, e = g[1], g[2]
            row.update(type="INV", start=s, end=e, size=e - s + 1, ins_size=0, alt_seq="", host_derived=0, source="",
                       source_strand="", refine_status="unique",
                       status=f"inversion linked from its two junctions ({sa} + {sb} reads; {kinds}): each junction's far "
                              f"side is the other end of {c}:{s}-{e} on the minus strand")
            n_inv += 1
        else:
            _, Y, s, e, strand, ma, mb = g
            seg = fa.fetch(c, s - 1, e).upper()
            alt = ma + (seg if strand == "+" else _rc(seg)) + mb
            row.update(type="INS", start=Y, end=Y, size=len(alt), ins_size=len(alt), alt_seq=_seq_id(alt),
                       source=f"{c}:{s}-{e}:{strand}", source_strand=strand, host_derived=1, alt_from_reference=1,
                       alt_extras=f"{ma}|{mb}" if ma or mb else "", refine_status="host_segment",
                       status=f"host-derived insertion linked from its two target junctions ({sa} + {sb} reads; {kinds}): "
                              f"the segment {c}:{s}-{e} ({strand}) is longer than the reads, its ALT is the reference "
                              f"segment" + (f" between {len(ma)} + {len(mb)} bp of the walks' own material" if ma or mb else ""))
            n_ins += 1
        new_rows.append(row); drop += rows_
    if drop:
        df = pd.concat([df.drop(index=drop), pd.DataFrame(new_rows)], ignore_index=True)
    # source verdict over every printed host-derived insertion
    ok = printed(df)
    dels = [(k, str(df.at[k, "contig"]), int(df.at[k, "start"]), int(df.at[k, "end"])) for k in df.index[ok]
            if str(df.at[k, "type"]) in DEL_TYPES]
    n_tra = n_ddup = 0
    for k in df.index[ok]:
        if str(df.at[k, "type"]) != "INS" or str(df.at[k, "host_derived"]) not in ("1", "1.0", "True"):
            continue
        src = parse_anchor(str(df.at[k, "source"]).split(";")[0])
        if src is None:
            continue
        c, s, e = src[0], src[1], src[2]
        Y = int(df.at[k, "start"])
        if c == str(df.at[k, "contig"]) and (abs(Y - e) <= tol or abs(Y - (s - 1)) <= tol):
            continue                                    # a tandem duplication: no svclass
        exc = [d for d in dels if d[1] == c and abs(d[2] - s) <= tol and abs(d[3] - e) <= tol]
        if exc:
            n_tra += 1
            eid = f"TRA{n_tra}"
            d = exc[0][0]
            ph = len(_names(df.at[k, "reads"]) & _names(df.at[d, "reads"]))
            for x in (k, d):
                df.at[x, "event_id"], df.at[x, "svclass"], df.at[x, "tra_phased"] = eid, "TRANSLOCATION", ph
                df.at[x, "source"], df.at[x, "source_strand"] = f"{c}:{s}-{e}:{src[3]}", src[3]
        else:
            n_ddup += 1
            df.at[k, "event_id"], df.at[k, "svclass"] = f"DDUP{n_ddup}", "DISPERSED_DUP"
            df.at[k, "source_strand"] = src[3]
            df.at[k, "source_ref_reads"] = _source_ref_reads(bam, c, s, e)
    df, n_views = _fold_junction_views(df, tail_of, alt_of, tol, fa=fa, bam=bam, pool=pool)
    if bam is not None:
        bam.close()
    fa.close()
    n_views += n_pre
    if n_views:
        log(f"refine: {n_views} row(s) that are views of a host-derived insertion's own junctions folded into it")
    if n_ins or n_inv or n_tra or n_ddup:
        log(f"refine: linked {n_ins} host-derived insertion(s) and {n_inv} inversion(s) from junction pairs; "
            f"{n_tra} translocation(s), {n_ddup} dispersed duplication(s)")
    return df
