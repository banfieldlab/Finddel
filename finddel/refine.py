"""Re-align one supporting read per breakpoint: reject repeat-caused calls, pin exact boundaries.

Inside a repeat the aligner's placement of a read end or of a split junction is arbitrary (the read can be shifted
by whole repeat units), so a "breakpoint" there is an alignment artefact, not an InDel. For every breakpoint of a
candidate row this module takes the supporting read with the longest reference anchor and asks two questions:

1. Does the read's anchor (up to ``anchor_len`` bases adjacent to the junction) place UNIQUELY on the reference?
   minimap2 (all chains) lists every locus covering >= 90 % of the anchor; edlib gives the exact edit distance to the
   two best loci. A second locus explaining the anchor as well as the first (within ``repeat_margin``) means the
   breakpoint position carries no information -> verdict ``repeat``. Up to ``max_reads`` reads are tried; the row
   is ``repeat`` only when every tested read is ambiguous at every junction.
2. Where exactly is the junction? The anchor is aligned with edlib (semi-global) to the reference window around the
   reported breakpoint; the last / first aligned base is the refined breakpoint. For deletions the micro-homology
   between the two sides is measured (HOMLEN) and the leftmost placement is reported (VCF convention).

The read that decided is recorded (``refine_read``) so the evidence can be inspected in IGV.
Coordinates: 1-based closed throughout, as in the candidate tables.

Per-side anchors (shuai, 2026-09-18). The anchor of a junction is the read sequence that the read's OWN alignment
places contiguously next to the junction: it stops at the first discontinuity of that alignment (a reference or
query jump >= 50 bp) or at ``anchor_len``. susan 604_C 159533->2465493: the supplementary alignment at the far side
was `64M1D623M1764D725M`, two multi-copy pieces (a 6-copy 689 bp repeat R and a 7-copy 725 bp segment S) chained
across a 1,764 bp reference gap; taken as one 1,412 bp anchor it "placed uniquely" (own identity 0.75, no other locus
covering 90 %), taken as the contiguous piece R it has six copies. A two-sided split row (DEL / REP / INS_PAIR /
REP_PAIR) with one unique and one repeat junction is no longer dropped as ``mixed``: the unique junction is
reported as a one-sided breakpoint (CLIP_R_ONLY / CLIP_L_ONLY, status ``one_sided``) with the deciding read's tail
in ``refine_tail`` - the same report a read whose far segment got MAPQ 0 receives in signals.py.

Two more rules (shuai, 2026-09-18, simulation grid test case on the repeat-laden reference):
- A copy on the OPPOSITE strand is not an alternative placement of a same-strand junction (DEL / INS / REP / pairs /
  clips): the read reads A|B, the inverted copy holds revcomp(A), and A|B cannot come from there. Only same-strand
  loci count as repeat copies for those junctions; inversion junctions keep both strands.
- A read whose ONE alignment runs through both junctions (a CIGAR deletion / insertion carrier, no SA) was placed by
  the aligner as a unit: if either junction's anchor is unique, the whole read is placed and so are both junctions
  (the 2 kb anchor of the other junction may lie in a repeat copy, but moving it there would detach the unique side).
  Split reads keep the per-junction rule: their two segments are placed independently (604_C 159533).

Rule 3, the repeat retest (shuai, 2026-09-18, simulation grid v1). ``anchor_len`` is a window, not a statement
about the repeat: inside a repeat unit LONGER than the window every junction has copies and the verdict is
``repeat`` whatever the read shows. Grid seed 2's replacement 423949-428948 sits 4 kb inside a 15 kb 3-copy
identical repeat; its 27 supporting reads start 4-11 kb before the repeat and place the junction unambiguously,
yet the 2 kb anchor has two copies and the row was dropped in all 20 cases. A ``repeat`` verdict is therefore
retested once with the read's WHOLE contiguously aligned block (``_contiguous_anchor`` without the anchor_len
cap); only a block that is still ambiguous over its full length makes the junction a repeat. The retest cannot
invent evidence: it is the same read, the same alignment, just not truncated.

Rule 4, the inverted segment (same date, grid seed 1 INV 51105-59104). A read carrying an inversion has three
alignments: the two flanks and, between them, the inverted copy itself, ONE alignment covering exactly [start, end]
on the opposite strand. That segment is the aligner's placement of both junctions at once: if it has no second
placement (there 6 of its 8 kb lie outside the repeat that holds the left junction), both junctions are placed,
and a `mixed` / `repeat` INV row stays an inversion (`_inversion_segment_pin`). Before, `mixed` had no rescue for
INV and the row (65 reads, exact coordinates) was dropped, leaving the clip row at the other junction as a
LOWER_BOUND insertion.

Rule 5, the copy test (round 13, 2026-09-21, the refine side of round 12's landing rule). The margin test of the
repeat verdict asks whether the read could have come from another locus AS WELL: a copy 2 % away scores 0.98
against the read's 0.999 at its own locus and is no alternative. That is right for a read of this genome and wrong
for a read of another genome whose copy of a dispersed element is 0.3 % from ONE host copy: it scores 0.997 there,
0.98 elsewhere, and the junction it carries (real in its own genome) is placed on this contig. On the IS-family
simulation those reads survived signals (both SA segments at MAPQ 23-60) and refine, as `SPLIT_REP` rows of
106-182 kb between two copies with 18-182 reads. So an anchor that another locus of the contig explains at
identity >= ``copy_identity`` (0.95, either strand: the property is the reference's, not the read's) is a repeat
copy too. Two limits keep rules 1 and 3 intact: the copy must lie AWAY from the anchor's own interval (inside a
tandem array the same block re-placed one unit over, with a one-unit gap, scores 0.98 and is not a copy), and the
strand rule of rule 1 applies (a same-strand junction's anchor is not judged by an opposite-strand copy; signals.py
and pair.py test both strands, so an inverted pair of two copies is caught there and not here). Rule 3's retest with
the read's whole contiguous block still applies, and a block reaching unique flank has no such copy. The same test
runs in signals.py on every supplementary segment's placed block (`RefIndex.block_is_repeat`) and in pair.py on
every landing (round 12).

Reads through the junction (same date, found when rule 3 revived a 5.5 kb 'duplication' in the 150 bp x 60 array
at 996195-1005194). The aligner may end an alignment inside a tandem array although the read continues
contiguously, and place the clipped bases again as a supplementary shifted by whole units; the pair of segments
then looks like a duplication (or a deletion) of the shift. Every junction read is therefore first asked whether
its soft-clipped remainder is simply the reference continuing across the junction (`_reads_through`, edlib SHW
against the flank on the clipped side): if so, this read has no junction there and gives no verdict. This is the
directional form of `_tail_is_reference_flank` and holds for every event type, because a read whose clip continues
the reference carries no variant at that point whatever the row claims.
"""
from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field
from typing import Optional

import mappy
import pandas as pd
import pysam

try:
    import edlib
except ImportError as e:  # pragma: no cover
    raise ImportError("finddel refine needs edlib: pip install edlib (into the finddel conda env)") from e

from . import platform
from .signals import junction_rules, read_identity, evidence_identity, quality_evidence_identity
from .normalize import RefSeq, canonical_deletion, canonical_inversion
from .pool import MM_F_ALL_CHAINS

RC = str.maketrans("ACGTacgtNn", "TGCAtgcaNn")

DEL_TYPES = ("DEL", "BIG_CIGAR_DEL", "BIG_SPLIT_DEL")
# round 28, 6a: the row types whose `mixed` verdict is deferred to the junction graph (their two-sided walk and their
# one-sided form at the unique junction are different strings, so the reads can tell them apart); a mixed DEL / pair
# row is rewritten one-sided by refine_row as before
MIXED_DEFERRED = ("INS", "REP")
# per row: list of (side, position). side R = reads LEAVE the reference after this base (last kept base);
# side L = reads ENTER the reference at this base (first kept base)
from .signals import alignment_junction_is_read
from .haplotype import junction_query  # moved to finddel/haplotype.py (2026-10-05)
from .haplotype import MARGIN, MOLECULE_FLANK, crosses


def junctions_for_row(r) -> list[tuple[str, int]]:
    t, s, e = r["type"], int(r["start"]), int(r["end"])
    if t in DEL_TYPES or t == "REP":
        return [("R", s - 1), ("L", e + 1)]
    if t == "INS":
        return [("R", s), ("L", s + 1)]
    if t in ("INS_PAIR", "REP_PAIR"):
        return [("R", s), ("L", e + 1)]
    if t in ("INV", "INV_JUNCTION", "INV_REPEAT"):
        return [("R", s - 1), ("L", e + 1)]
    if t == "DUP":
        return [("R", e), ("L", s)]          # reads leave after the last duplicated base and re-enter at the first
    if t == "CLIP_R_ONLY":
        return [("R", s)]
    if t == "CLIP_L_ONLY":
        return [("L", s)]
    return []


@dataclass
class JunctionResult:
    side: str
    pos: int
    status: str                      # unique / repeat / short_anchor / no_read
    read: Optional[str] = None
    anchor_len: int = 0
    refined: Optional[int] = None    # refined breakpoint (same meaning as pos)
    alt_locus: Optional[str] = None
    tested: int = 0
    identity: Optional[float] = None
    alt_contigs: list = field(default_factory=list)   # other contigs explaining the anchor as well (not a repeat verdict)
    tail: str = ""                   # the deciding read's whole remainder beyond the junction (reference orientation)
    spans_event: bool = False        # the deciding read's ONE alignment covers both junctions of the row (CIGAR carrier)
    alt_covers: bool = False         # the repeat copy explains the read's WHOLE contiguous block at this junction (within 100 bp at each end)
    covers_by_read: dict = field(default_factory=dict)   # that value per read tested (rule (b) asks it of the carrier itself)
    by_read: dict = field(default_factory=dict)   # refined position per uniquely placed read (deletions pair R and L per read)
    full_anchor: bool = False        # the anchor_len window was ambiguous and the read's whole contiguous block decided
    identities: list = field(default_factory=list)   # anchor identity at the own locus of every uniquely placed read tested
                                     # (the audit's junction_n995 / relative_strain evidence, written as `junction_ids`)
    seqs: dict = field(default_factory=dict)   # the whole read (reference orientation) of every uniquely placed read
                                               # (by_read's keys), for M218's test of the row's haplotype


class Refiner:
    def __init__(self, ref_fasta: str, bam_path: str, anchor_len: int = 2000, min_anchor: int = 500,
                 repeat_margin: float = 0.005, max_reads: int = 3, max_shift: int = 50, tol: int = 500,
                 tail_probe: int = 500, min_identity: float = 0.995, idx=None, retest_full_anchor: bool = True,
                 copy_identity: float = 0.95, ins_fastas=None):
        self.fa = pysam.FastaFile(ref_fasta)
        self.bam = pysam.AlignmentFile(bam_path, "rb")
        self.idx = idx or mappy.Aligner(ref_fasta,
                                        preset=platform.active().map_preset, extra_flags=MM_F_ALL_CHAINS, best_n=1000)
        if not self.idx:
            raise RuntimeError("cannot index " + ref_fasta)
        self.W, self.min_anchor, self.margin = anchor_len, min_anchor, repeat_margin
        self.max_reads, self.max_shift, self.tol, self.tail_probe = max_reads, max_shift, tol, tail_probe
        self.min_identity = min_identity
        self.retest_full_anchor = retest_full_anchor   # rule 3; False reproduces the anchor_len-only verdict
        self.copy_identity = copy_identity             # rule 5 (round 13): a copy of the anchor at this identity is a repeat copy
        self._len = dict(zip(self.fa.references, self.fa.lengths))
        self._ref = RefSeq(self.fa)
        # the reference as the read-level junction reads it (haplotype.junction_query: a split gap that continues
        # the alignment in place is its own bases)
        self._fetch = lambda c, s, e: self._ref.seq(c)[max(s, 0):max(e, 0)] if c in self._len else None
        self._ref_fasta, self._ref_index = ref_fasta, None
        # the SA segments signals.py pairs with an alignment (its MAPQ, identity and repeat-copy rules)
        self._gap_rules = junction_rules(min_identity, block_is_repeat=self._block_is_repeat)
        # the exported insert FASTAs (M218: the ALT of an INS / REP row, resolved by its alt_seq pointer when the row's
        # haplotype is built; read once, at the first such row)
        self.ins_fastas, self._ins_lookup = list(ins_fastas or []), None

    # ---------------------------------------------------------------- reads
    def _candidate_alignments(self, contig: str, side: str, pos: int, names: set[str]):
        """(anchor_len, alignment) for supporting reads whose alignment reaches the junction."""
        L = self._len.get(contig)
        if L is None:
            return []
        out = []
        for a in self.bam.fetch(contig, max(0, pos - 1 - self.tol), min(L, pos + self.tol)):
            if a.query_name not in names or a.query_sequence is None or a.is_unmapped:
                continue
            idt = evidence_identity(a, read_identity(a))      # the relatedness bar: hifi = the observed identity, ont = the confident-base identity (0.0 without one)
            if idt is not None and idt < self.min_identity:
                continue
            # every alignment of a supporting read at the junction is a candidate, whatever its MAPQ: a low MAPQ
            # only says the aligner saw another placement, and the anchor test below decides whether that other
            # placement is on the same contig (repeat) or on another contig (alternative allele, not a repeat)
            low_mapq = a.mapping_quality < 20 and not a.is_secondary
            if side == "R":
                # alignment must end at (clip / split) or run through (CIGAR gap) the junction
                if a.reference_end < pos - self.tol or a.reference_start >= pos:
                    continue
                anchor = min(pos, a.reference_end) - a.reference_start
            else:
                if a.reference_start > pos - 1 + self.tol or a.reference_end <= pos - 1:
                    continue
                anchor = a.reference_end - max(pos - 1, a.reference_start)
            # a read whose alignment continues past the junction (CIGAR gap) places both sides in one alignment and
            # is preferred over a clipped read, whose clip position depends on micro-homology
            carrier = (a.reference_end > pos + 50) if side == "R" else (a.reference_start < pos - 1 - 50)
            # ... but only an alignment that HAS a junction at pos (a clip, a split end or a CIGAR gap within tol) is
            # evidence. A supporting read's OTHER segment often runs straight through pos: for a tandem duplication
            # [start, end] the segment that re-enters at start continues through end and the one leaving at end came
            # through start, so the per-read choice below used to pick a through-running segment for both junctions
            # of every DUP, find no junction in it, and leave the row `short_anchor` (unrefined, written to the VCF;
            # grid long seed 1 1000981-1003394, two reads of the 150 bp x 60 array whose clips continue the reference)
            if self._junction_query_index(a, side, pos) is None:
                continue
            out.append((anchor, a, carrier, low_mapq))
        # confidently placed alignments first (a low-MAPQ segment is only used when a read has nothing better at this
        # junction), then spanning carriers before clipped reads, then longest anchor
        out.sort(key=lambda x: (x[3], not x[2], -x[0]))
        out = [(anc, a) for anc, a, _, _ in out]
        # one entry per read (best anchor)
        seen, uniq = set(), []
        for anc, a in out:
            if a.query_name in seen:
                continue
            seen.add(a.query_name); uniq.append((anc, a))
        return uniq

    def _junction_query_index(self, a: pysam.AlignedSegment, side: str, pos: int, pairs=None) -> Optional[int]:
        """`_junction_query` without the reference position."""
        jq = self._junction_query(a, side, pos, pairs)
        return None if jq is None else jq[0]

    def _junction_query(self, a: pysam.AlignedSegment, side: str, pos: int, pairs=None) -> Optional[tuple[int, int]]:
        """The read's own junction nearest to `pos` (finddel/haplotype.py `junction_query`, within self.tol)."""
        jq = junction_query(a, side, pos, self.tol, pairs, fetch=self._fetch, gap_rules=self._gap_rules)
        # a junction whose read flanks are unread stretches is no junction (signals.junction_is_read; ont only)
        return None if jq is None or not alignment_junction_is_read(a, jq[0]) else jq

    def _block_is_repeat(self, contig: str, r_st: int, r_en: int) -> bool:
        """signals.py's repeat-copy rule for an SA segment (pair.RefIndex.block_is_repeat), asked only once a split
        gap is read as a segment's own bases. It shares this Refiner's all-chains index (one per run, built in the
        parent before the workers fork), so no worker builds a second index of the reference."""
        if self._ref_index is None:
            from .pair import RefIndex
            self._ref_index = RefIndex(self._ref_fasta, all_chains=self.idx)
        return self._ref_index.block_is_repeat(contig, r_st, r_en)

    @staticmethod
    def _far_ref(pairs, j: int, n: int, side: str) -> Optional[int]:
        """The 0-based reference index the read's own alignment gives the far base of its anchor of n bases at the
        junction query index j (R: the anchor is q[j - n:j], its far base j - n; L: q[j:j + n], its far base
        j + n - 1): the nearest aligned base inside the anchor, moved by the query distance to the far base. None
        when no base of the anchor is aligned (`_anchor_verdict` then takes the end of the own interval)."""
        from bisect import bisect_left, bisect_right
        qs = [q for q, _ in pairs]
        if side == "R":
            k = bisect_left(qs, j - n)
            return pairs[k][1] - (pairs[k][0] - (j - n)) if k < len(pairs) and pairs[k][0] < j else None
        k = bisect_right(qs, j + n - 1) - 1
        return pairs[k][1] + (j + n - 1 - pairs[k][0]) if k >= 0 and pairs[k][0] >= j else None

    def _contiguous_anchor(self, pairs, j: int, side: str, limit: Optional[int] = None) -> int:
        """Read bases next to the junction (before j for R, from j for L) that the read's own alignment places
        contiguously: the run of aligned pairs walking away from the junction stops at a reference or query jump
        >= 50 bp (the same discontinuity rule as _junction_query_index) or at ``limit`` (default anchor_len). A
        supplementary alignment that chains two repeat pieces across a long reference gap therefore yields the
        piece adjacent to the junction, not the chain (module docstring). ``limit`` = read length gives the whole
        contiguously aligned block, which is what the repeat retest uses."""
        from bisect import bisect_left, bisect_right
        W = self.W if limit is None else limit
        qs = [q for q, _ in pairs]
        # a junction moved over read bases that continue the alignment in place (haplotype.in_place_junction) lies
        # beyond the alignment's first / last aligned base: those bases are part of the contiguous block
        if side == "R":
            k = bisect_right(qs, j - 1) - 1
            if k < 0:
                return 0
            q_end = pairs[k][0]
            extra = j - 1 - q_end if k == len(pairs) - 1 else 0
            while k > 0 and q_end - pairs[k - 1][0] < W and pairs[k][0] - pairs[k - 1][0] < 50 and pairs[k][1] - pairs[k - 1][1] < 50:
                k -= 1
            return q_end - pairs[k][0] + 1 + max(extra, 0)
        k = bisect_left(qs, j)
        if k >= len(pairs):
            return 0
        q_start = pairs[k][0]
        extra = q_start - j if k == 0 else 0
        while k < len(pairs) - 1 and pairs[k + 1][0] - q_start < W and pairs[k + 1][0] - pairs[k][0] < 50 and pairs[k + 1][1] - pairs[k][1] < 50:
            k += 1
        return pairs[k][0] - q_start + 1 + extra

    # ---------------------------------------------------------------- repeat test
    def _loci(self, seq: str):
        """Loci explaining >= 90 % of seq, best first, as (identity, hit)."""
        hits = [h for h in self.idx.map(seq) if (h.q_en - h.q_st) >= 0.9 * len(seq)]
        scored = [(self._identity_at(seq, h.ctg, h.r_st, h.r_en, h.strand), h) for h in sorted(hits, key=lambda h: -h.mlen)[:5]]
        scored.sort(key=lambda x: -x[0])
        return scored

    def _identity_at(self, seq: str, ctg: str, r_st: int, r_en: int, strand: int = 1) -> float:
        """Identity of `seq` placed freely (edlib HW) inside the reference window [r_st - 100, r_en + 100)."""
        L = self._len[ctg]
        window = self.fa.fetch(ctg, max(0, r_st - 100), min(L, r_en + 100))
        q = seq if strand == 1 else seq.translate(RC)[::-1]
        ed = edlib.align(q, window, mode="HW", task="distance")["editDistance"]
        return 1 - ed / max(len(seq), 1)

    def _anchor_verdict(self, anchor: str, contig: str, side: str, pos: int, same_strand_only: bool = True,
                        far_ref: Optional[int] = None):
        """('unique'|'repeat', identity_at_own_locus, alt_locus, alt_contigs, alt_covers).

        ``alt_covers``: the repeat copy that gave the verdict explains the anchor all but <= 100 bp at each end, i.e.
        the anchor lies inside the copy, the frame of signals.py's `block_is_repeat` (slack 100 bp); False for a
        unique verdict.

        The read's OWN placement is the hit whose boundary coincides with the junction (R: hit ends at pos, L: hit
        starts at pos, +-50 bp). Every other locus ON THE SAME CONTIG that explains >= 90 % of the anchor within
        ``repeat_margin`` of the own identity is a repeat copy (tandem arrays included) -> 'repeat'. With
        ``same_strand_only`` (same-strand junctions: DEL / INS / REP / pairs / clips) a copy on the opposite strand
        is not a repeat copy: the junction A|B cannot be produced at a locus holding revcomp(A) (module docstring).
        Loci on OTHER contigs are recorded (alt_contigs) but never give a repeat verdict: in the non-competitive
        mode alternative alleles and related strains sit on separate contigs by design (shuai, 2026-09-16).

        Rule 5 (round 13, the refine side of round 12's landing rule): a locus of the contig AWAY from the anchor's
        own interval that explains the anchor at identity >= ``copy_identity`` (0.95) is a repeat copy TOO, however
        much better the own locus scores (the strand rule of rule 1 applies to it as to the margin test). The margin test asks "could this read have come from the other copy"; that is the right
        question for a read of this genome, whose 0.999 identity at its own copy against 0.98 at the other decides
        it. It is the wrong question for a read of another genome whose copy of the element is 0.3 % from one host
        copy: it scores 0.997 there and 0.98 at the others, passes the margin, and its junction is placed in this
        genome although it was never here (IS-family simulation: `SPLIT_REP` rows of 106-182 kb between two copies
        from 18-182 foreign reads, host `SPLIT_DEL` / `SPLIT_INV` at MAPQ 28-39 inside copies). Rule 3's retest with
        the read's whole contiguous block still decides: a block that reaches unique flank has no copy covering
        >= 90 % of it and is unique.

        M212 (2026-12-04): the own placement is also a hit that ENDS where the read's own alignment ends the anchor
        (`far_ref`, the 0-based reference index of the anchor's far base on that alignment: its last base for L, its
        first for R; without it the end of the own interval). Inside an array of short units the mapper re-places
        the anchor's junction end one or a few units over and comes back with a gap of that size (HG002 chr20 DEL
        60632660-60633542 in 73 bp units: every hit of the anchor after the deletion read 207M75D...1501M, beginning
        73 bp left of the junction and rejoining the read's own diagonal). That is the read's own block drawn with
        a detour, not another locus: the block is placed by where it leaves the array. Taken for a copy it made
        every such block a repeat of itself, at the 2 kb anchor (no hit began on the own diagonal) and at the
        whole block (rule 3: one unit's gap in 18 kb is 0.4 % of the identity, inside `repeat_margin`), and the
        deletion was rewritten as a one-sided breakpoint its CIGAR carriers cannot be fitted to. A block that
        never leaves the array has shifted placements that end shifted, and stays a repeat."""
        loci = self._loci(anchor)
        if not loci:
            return "unique", None, None, [], False   # anchor did not map at all: cannot claim a repeat

        # what the anchor claims: its own reference interval (0-based half-open), R ends at pos, L starts at pos
        own_iv = (pos - len(anchor), pos) if side == "R" else (pos - 1, pos - 1 + len(anchor))

        def is_own(h):
            # the anchor's own placement: a same-strand hit on the anchor's own diagonal at the junction end, whatever
            # its extent. mappy returns, for a block that begins or ends in a short tandem repeat, a PARTIAL chain of
            # the block on its own diagonal (grid v4 seed 1 DEL 743248-743547 in the 60 bp x 60 array: the 8,055 bp
            # block after the L junction chained from its 208th base); tested by its boundary alone that chain was
            # another locus, rule 3's retest called the block a repeat and only rule (b) rescued the row
            # (2026-09-23; the self-diagonal case of pair.py `_block_is_repeat`).
            if h.ctg != contig or h.strand != 1:
                return False
            diag = h.r_en - h.q_en if side == "R" else h.r_st - h.q_st
            if abs(diag - own_iv[0]) <= 50:
                return True
            # M212: a hit reaching the anchor's far end at the reference base the read's own alignment puts there
            if side == "L":
                return h.q_en >= len(anchor) - 100 and abs((h.r_en - 1) - (far - (len(anchor) - h.q_en))) <= 50
            return h.q_st <= 100 and abs(h.r_st - (far + h.q_st)) <= 50
        far = far_ref if far_ref is not None else (own_iv[1] - 1 if side == "L" else own_iv[0])
        own = [x for x in loci if is_own(x[1])]
        if own:
            # scored over the anchor's own interval: `_loci` scores a partial chain in the window around the chain
            # alone, where the bases it left out count as errors
            ref_id = self._identity_at(anchor, contig, own_iv[0], own_iv[1])
        else:
            ref_id = max(x[0] for x in loci if x[1].ctg == contig) if any(x[1].ctg == contig for x in loci) else loci[0][0]
        # rule 5: the alternative locus must be a COPY elsewhere, not this locus re-placed. Inside a tandem array
        # an anchor that starts in the array and runs into unique flank is re-placed one unit over with a one-unit
        # gap at identity 0.98 (150 bp in 9 kb), which is what rule 3 exists to place; such a placement overlaps
        # the anchor's own interval and is not a copy.
        apart = lambda h: h.r_en <= own_iv[0] or h.r_st >= own_iv[1]
        same = [x for x in loci if x[1].ctg == contig and not is_own(x[1]) and (x[1].strand == 1 or not same_strand_only)
                and (x[0] >= ref_id - self.margin or (x[0] >= self.copy_identity and apart(x[1])))]
        other = [x for x in loci if x[1].ctg != contig and x[0] >= ref_id - self.margin]
        alt_contigs = list(dict.fromkeys(h.ctg for _, h in other))
        if same:
            alt_id, alt = same[0]
            covers = alt.q_st <= 100 and alt.q_en >= len(anchor) - 100
            return "repeat", ref_id, f"{alt.ctg}:{alt.r_st + 1}-{alt.r_en}:{'+' if alt.strand == 1 else '-'}", alt_contigs, covers
        return "unique", ref_id, None, alt_contigs, False

    def _inversion_segment_pin(self, contig: str, start: int, end: int, names: set[str]) -> Optional[str]:
        """An inversion's own segment as evidence (rule 4). A read that carries the inversion has THREE alignments:
        the two flanks and, between them, the inverted copy itself, which the aligner placed as ONE unit covering
        exactly [start, end] on the opposite strand. If that segment has no second placement, both of its ends are
        placed with it, even where the 2 kb anchor of a junction (and the read's contiguous block at it) lies inside
        a repeat copy. Returns the read whose segment decided, or None."""
        L = self._len.get(contig)
        if L is None:
            return None
        cands = []
        for a in self.bam.fetch(contig, max(0, start - 1 - self.tol), min(L, end + self.tol)):
            if a.query_name not in names or a.is_secondary or a.query_sequence is None:
                continue
            if abs(a.reference_start + 1 - start) > self.tol or abs(a.reference_end - end) > self.tol:
                continue
            seg = a.query_alignment_sequence
            if seg and len(seg) >= self.min_anchor:
                cands.append((len(seg), a.query_name, seg))
        cands.sort(reverse=True)
        for _, name, seg in cands[:self.max_reads]:
            loci = self._loci(seg)
            own = [x for x in loci if x[1].ctg == contig and abs(x[1].r_st + 1 - start) <= self.tol
                   and abs(x[1].r_en - end) <= self.tol]
            if not own:
                continue
            # both strands count here: the segment is a copy of the reference interval, and a locus holding it in
            # either orientation is a placement the aligner could have chosen for this read segment
            other = [x for x in loci if x[1].ctg == contig and x not in own and x[0] >= own[0][0] - self.margin]
            if not other:
                return name
        return None

    def _reads_through(self, a: pysam.AlignedSegment, side: str, contig: str, pos: int) -> bool:
        """The read's soft-clipped remainder IS the reference continuing across the junction (R: it aligns as a
        prefix of the reference from pos + 1 on; L: as a suffix of the reference up to pos - 1). Then this read has no
        junction here at all: the aligner ended the alignment inside a repeat and re-placed the clipped bases as a
        shifted supplementary segment (grid seed 1, 150 bp x 60 array 996195-1005194: read sim3316 aligned
        999630-1009174 with a 2,088 bp clip that continues the reference at 997542-999629; the same 5,554 bases
        were also placed 14 units downstream as a supplementary, which made a 5.5 kb 'duplication')."""
        q = a.query_sequence
        clip = q[a.query_alignment_end:] if side == "R" else q[:a.query_alignment_start]
        return self._continues_reference(clip, side, contig, pos)

    def _continues_reference(self, clip: str, side: str, contig: str, pos: int) -> bool:
        """Do the bases beyond the junction continue the reference ACROSS it: R, the clip aligns as a prefix of the
        reference from pos + 1 on; L, as a suffix of the reference up to pos - 1 (edlib SHW, anchored at the
        junction, <= 3 % edits)? A copy of the same bases ELSEWHERE in the neighbourhood is not a continuation."""
        if len(clip) < 100:
            return False
        L = self._len[contig]
        slack = 50 + len(clip) // 20
        if side == "R":
            window = self.fa.fetch(contig, min(L, pos), min(L, pos + len(clip) + slack))
        else:
            window = self.fa.fetch(contig, max(0, pos - 1 - len(clip) - slack), max(0, pos - 1))
            clip, window = clip[::-1], window[::-1]
        if len(window) < len(clip) - slack:
            return False
        res = edlib.align(clip, window, mode="SHW", task="distance")
        return 0 <= res["editDistance"] <= 0.03 * len(clip)

    def _tail_is_reference_flank(self, tail: str, side: str, contig: str, pos: int) -> bool:
        """The bases beyond the junction (the tail probe of a clipped read, or the inserted sequence of an exact INS)
        continue the reference across the junction: an alignment shift inside a tandem array, not novel sequence.
        Directional since 2026-09-23 (`_continues_reference`, the form `_reads_through` always had): the earlier
        test asked whether the tail matched the reference ANYWHERE within len(tail) + 3 kb of the junction, and an
        IS copy inserted 2.9 kb from a copy of its family (stress test s2 311242) had its exact insertion, closed by
        a crossing read, refused as "reference flank" because the tail IS that copy, 2.9 kb away."""
        return self._continues_reference(tail, side, contig, pos)

    # ---------------------------------------------------------------- boundary
    def _refine_position(self, seg: str, side: str, contig: str, pos: int) -> Optional[int]:
        """Align the anchor segment to the reference window around pos; return the refined junction base."""
        if len(seg) < 100:
            return None
        L = self._len[contig]
        if side == "R":
            ws, we = max(0, pos - len(seg) - 200), min(L, pos + 200)
        else:
            ws, we = max(0, pos - 1 - 200), min(L, pos - 1 + len(seg) + 200)
        window = self.fa.fetch(contig, ws, we)
        res = edlib.align(seg, window, mode="HW", task="locations")
        if res["editDistance"] < 0 or not res["locations"]:
            return None
        if res["editDistance"] > 0.05 * len(seg):
            return None
        st, en = res["locations"][0]
        return ws + en + 1 if side == "R" else ws + st + 1

    # ---------------------------------------------------------------- per junction
    def refine_junction(self, contig: str, side: str, pos: int, names: set[str], check_tail: bool,
                        same_strand_only: bool = True, other_pos: Optional[int] = None,
                        prefer: Optional[set] = None) -> JunctionResult:
        """Verdict for one junction. Reads are tried best anchor first (up to max_reads). The verdict is ``unique`` as
        soon as one read places uniquely; the refined position is the most common value over the unique reads tested
        (a sequencing error at the junction of a single read would otherwise move the breakpoint by a base).
        ``other_pos``: the row's other junction; ``spans_event`` records whether the deciding read's alignment covers
        both (a CIGAR carrier placed as one unit)."""
        cands = self._candidate_alignments(contig, side, pos, names)
        if prefer:
            cands.sort(key=lambda x: x[1].query_name not in prefer)   # stable: reads that decided the other junction first
        if not cands:
            return JunctionResult(side, pos, "no_read")
        res = JunctionResult(side, pos, "short_anchor")
        positions: list[int] = []
        first_unique_read = None
        # the reads that decided the other junction are tried first (a deletion's R and L from one read), but they
        # must not USE UP the budget of max_reads: at grid v4 seed 10 DEL 922423-922522 (100 bp inside an identical
        # 2 kb copy, 15 carriers) the three best-anchored reads of the R junction were the three that end soonest
        # after it, inside the copy, and the L junction never saw a read that leaves the copy (2026-09-23)
        order = cands[:self.max_reads]
        if prefer:
            pref = [x for x in cands if x[1].query_name in prefer]
            order = pref + [x for x in cands if x[1].query_name not in prefer][:self.max_reads]
        for anchor_len, a in order:
            res.tested += 1
            pairs = a.get_aligned_pairs(matches_only=True)
            jq = self._junction_query(a, side, pos, pairs)
            if jq is None:
                continue
            j, rpos = jq                     # the read's own junction; every test below asks it, not the row's pos
            q = a.query_sequence
            n = min(self.W, self._contiguous_anchor(pairs, j, side))
            anchor = q[max(0, j - n):j] if side == "R" else q[j:j + n]
            tail = q[j:j + self.tail_probe] if side == "R" else q[max(0, j - self.tail_probe):j]
            whole_tail = q[j:] if side == "R" else q[:j]
            if len(anchor) < self.min_anchor:
                if res.status != "unique":
                    res.read, res.anchor_len = a.query_name, len(anchor)
                continue
            anchor_len_used = len(anchor)
            if self._reads_through(a, side, contig, rpos):
                # no junction in this read (docstring of _reads_through); like a tail that is reference flank
                if res.status != "unique":
                    res.read, res.anchor_len, res.alt_locus = a.query_name, len(anchor), f"{contig}:reads_through_junction"
                    res.status = "repeat"
                continue
            verdict, ident, alt, alt_ctgs, covers = self._anchor_verdict(anchor, contig, side, rpos, same_strand_only,
                                                                         far_ref=self._far_ref(pairs, j, len(anchor), side))
            used_full = False
            if verdict == "repeat" and self.retest_full_anchor:
                # the anchor_len window can be shorter than the repeat unit, and then EVERY junction inside a long
                # repeat looks arbitrary although the read's own alignment reaches far beyond the repeat and places
                # the junction unambiguously. Ask the read's whole contiguous block before calling it a repeat
                # (module docstring, rule 3).
                n_full = self._contiguous_anchor(pairs, j, side, limit=len(q))
                if n_full > n:
                    full = q[max(0, j - n_full):j] if side == "R" else q[j:j + n_full]
                    v2, id2, alt2, ctg2, covers = self._anchor_verdict(full, contig, side, rpos, same_strand_only,
                                                                       far_ref=self._far_ref(pairs, j, n_full, side))
                    if v2 == "unique":
                        verdict, ident, alt, alt_ctgs = v2, id2, alt2, ctg2
                        # the position must come from the segment that decided: the anchor_len window alone would be
                        # placed at an arbitrary repeat copy by edlib and move the breakpoint by whole units
                        anchor, anchor_len_used, used_full = full, n_full, True
            for c_ in alt_ctgs:
                if c_ not in res.alt_contigs:
                    res.alt_contigs.append(c_)
            if verdict == "unique" and check_tail and self._tail_is_reference_flank(tail, side, contig, rpos):
                verdict, alt = "repeat", f"{contig}:tail_is_reference_flank"
            if verdict == "unique":
                if ident is not None:
                    # `junction_ids` is only REPORTED (JUNCTION_N995 / JUNCTION_ID / STRAIN_MISMATCH, a relatedness
                    # reading): in the ont profile it carries the anchor identity + the anchor's predicted error
                    qq = a.query_qualities
                    aq = None if qq is None else (qq[max(0, j - anchor_len_used):j] if side == "R" else qq[j:j + anchor_len_used])
                    res.identities.append(round(float(quality_evidence_identity(ident, aq, whole=True)), 4))
                if first_unique_read is None:
                    first_unique_read = a.query_name
                    res.read, res.anchor_len, res.identity, res.alt_locus = a.query_name, anchor_len_used, ident, None
                    res.status = "unique"
                    res.full_anchor = used_full
                    res.tail = whole_tail
                    if other_pos is not None:
                        # a property of THIS alignment, not of the read: a read carrying a second event within its
                        # length has an SA for that event (stress s2 202623, cell 8's [IS_2540][878 bp][IS_1448]:
                        # the 2544I carrier ends 454 bp into IS_1448, whose tail is placed at another copy), and
                        # the alignment through both junctions of this row pins them all the same (round 18)
                        lo, hi = min(pos, other_pos), max(pos, other_pos)
                        res.spans_event = a.reference_start + 1 <= lo - 50 and a.reference_end >= hi + 50
                p = self._refine_position(anchor, side, contig, rpos)
                if p is not None:
                    positions.append(p)
                    res.by_read[a.query_name] = p
                    if q and len(q) == a.infer_read_length():      # the whole read (finddel map soft-clips, -Y)
                        res.seqs[a.query_name] = q
            elif res.status != "unique":
                res.read, res.anchor_len, res.identity, res.alt_locus = a.query_name, len(anchor), ident, alt
                res.status = "repeat"
                res.alt_covers = covers
            if verdict == "repeat":
                res.covers_by_read[a.query_name] = covers
        if positions:
            # mode; ties resolved towards the first (best-anchored / spanning) read's value
            counts = {}
            for p in positions:
                counts[p] = counts.get(p, 0) + 1
            best = max(counts.values())
            res.refined = next(p for p in positions if counts[p] == best)
        return res

    # ---------------------------------------------------------------- per row
    def refine_row(self, r) -> dict:
        out = dict(refine_read="", refine_status="no_read", refine_reads_tested=0, refine_alt_locus="", refine_alt_contigs="",
                   homlen="", orig_start=int(r["start"]), orig_end=int(r["end"]), refine_note="", junction_asym="", refine_tail="",
                   junction_ids="")
        juncs = junctions_for_row(r)
        names = set(str(r["reads"]).split(",")) if isinstance(r.get("reads"), str) and r["reads"] else set()
        if r["type"] == "INS" and str(r.get("host_derived", "")) in ("1", "1.0", "True"):
            # A host-derived insertion (haplotype.events_from_path: its walk holds a host segment whole): its inserted
            # sequence IS reference sequence (the SOURCE segment), so the clip model below does not apply - a carrier
            # written with a CIGAR deletion Y -> s (one alignment through the target) ends its alignment past the
            # target, and its trailing clip, the next piece of the segment, "continues the reference" from Y + 1
            # whenever the segment lies right of Y (the translocation grid, tra_af1.0_s2 tra7: INS 497422 turned
            # into a one-sided BND as "reads_through_junction"). Its junctions were placed by the walk's description
            # (uniquely placed host blocks): the row is kept as it is; the graph judges its reads.
            out["refine_status"] = "host_segment"
            out["refine_note"] = f"target of a host-derived insertion of {r.get('source')}: junctions are the event's adjacencies"
            return out
        if not juncs or not names:
            out["refine_status"] = "no_read" if juncs else "not_applicable"
            return out
        # A row derived from a decomposed replacement (candidates.decompose_replacement, M32): its reads are the
        # compound haplotype's carriers, whose alignments break at the REPLACEMENT's junctions (the reference block
        # between the two events lies inside the inserted / clipped bases, so no read has an alignment
        # discontinuity at the derived event's own junction). The anchors are therefore tested at the replacement's
        # junctions, where the reads are placed, and the derived coordinates, which come from the sequence, are
        # kept: the deciding read placing "the junction" 157 bp away is the sibling event, not a contradiction
        # (stress seeds 4-6 s5 DEL 31602-39601 beside its INS at 31444, `inconsistent`; the near set s1 963873,
        # `mixed` from an 84 bp anchor between the two events).
        derived = None
        st_txt = r.get("status", "")
        if isinstance(st_txt, str):
            m = re.search(r"decomposed from the replacement (\d+)-(\d+)", st_txt)
            if m and len(juncs) == 2:
                derived = (int(m.group(1)) - 1, int(m.group(2)) + 1)
                juncs = [("R", derived[0]), ("L", derived[1])]
        contig = r["contig"]
        # junctions whose far side is clipped / inserted sequence: that sequence must not be reference flank
        tail_junctions = {"INS_PAIR": {"R", "L"}, "REP_PAIR": {"R", "L"}, "CLIP_R_ONLY": {"R"}, "CLIP_L_ONLY": {"L"},
                          "INS": {"R", "L"}}.get(r["type"], set())
        is_inv = r["type"] in ("INV", "INV_JUNCTION", "INV_REPEAT")
        results = []
        for k, (side, pos) in enumerate(juncs):
            # the second junction tries the reads that decided the first one first, so that a deletion's two
            # breakpoints come from the SAME reads (see the pairing below)
            prefer = set(results[0].by_read) if results and r["type"] in DEL_TYPES + ("REP",) else None
            results.append(self.refine_junction(contig, side, pos, names, side in tail_junctions, same_strand_only=not is_inv,
                                                other_pos=(juncs[1 - k][1] if len(juncs) == 2 else None), prefer=prefer))
        statuses = [x.status for x in results]
        out["refine_read"] = ",".join(dict.fromkeys(x.read for x in results if x.read))
        out["refine_reads_tested"] = sum(x.tested for x in results)
        out["refine_alt_locus"] = ";".join(x.alt_locus for x in results if x.alt_locus)
        out["refine_alt_contigs"] = ",".join(dict.fromkeys(c for x in results for c in x.alt_contigs))
        # the identity of every uniquely placed read at each junction, side by side (R:...;L:...): the audit's
        # junction_n995 / relative_strain / junction_strain_mismatch evidence, written by `finddel vcf` as
        # JUNCTION_N995 / JUNCTION_ID / STRAIN_MISMATCH (information only, 2026-10-03)
        out["junction_ids"] = ";".join(f"{x.side}:" + ",".join(f"{v:.4f}" for v in x.identities) for x in results if x.identities)
        verdicts = [s for s in statuses if s in ("unique", "repeat")]
        if not verdicts:
            status = "short_anchor" if "short_anchor" in statuses else "no_read"
        elif all(v == "unique" for v in verdicts):
            status = "unique"
        elif all(v == "repeat" for v in verdicts):
            status = "repeat"
        else:
            status = "mixed"
        t = r["type"]
        if status == "mixed" and t in DEL_TYPES + ("REP", "INS"):
            # a carrier read whose ONE alignment runs through both junctions was placed as a unit: the unique junction
            # pins the read, and the other junction follows from the read's own CIGAR (module docstring, rule 2).
            # NOT when the read's whole contiguous block at the repeat junction lies inside the copy (shuai
            # 2026-09-23, stress test M27): then the aligner chose that copy among all copies of the element and the
            # "deletion up to the copy" is one reading of a read that equally reads as an insertion of the element
            # at the unique junction; a block anchored in no unique base pins nothing (signals.py strips such
            # terminal blocks before any signal is made; this is the same rule where a row still arrives here).
            good = next(x for x in results if x.status == "unique")
            bad = next(x for x in results if x.status == "repeat")
            # An INSERTION has one breakpoint: the carrier's I gap consumes no reference, so its block inside the
            # copy names no far coordinate and the unique side alone places the insertion (signals.py joins such
            # blocks by the same argument); the gate is for a DEL / REP whose far breakpoint IS the placement of
            # that block (grid v4 seed 1 INS 974593 inside a native 1,659 bp array: 2 carriers, dropped as `mixed`).
            if good.spans_event and (t == "INS" or not bad.covers_by_read.get(good.read, bad.alt_covers)):
                status = "unique"
                out["refine_note"] = (f"junction {bad.side} {bad.pos} anchor has a repeat copy ({bad.alt_locus}) but the deciding read "
                                      f"{good.read} runs through both junctions in one alignment and is pinned by junction {good.side}")
                if good.refined is not None:
                    span = int(r["end"]) - int(r["start"]) + 1 if t != "INS" else 0
                    bad.refined = good.refined + span + 1 if good.side == "R" else good.refined - span - 1
                    bad.status = "unique"
        if status in ("mixed", "repeat") and is_inv:
            # rule 4: the inverted segment itself is one alignment covering both junctions, so its placement places
            # them both. Without this an inversion inside a long repeat is dropped although its reads carry it
            # exactly (grid seed 1 INV 51105-59104: 65 reads, 7 of them with the segment at MAPQ 60).
            pin = self._inversion_segment_pin(contig, int(r["start"]), int(r["end"]), names)
            if pin:
                bad = next((x for x in results if x.status == "repeat"), None)
                where = f"junction {bad.side} {bad.pos} lies in a repeat ({bad.alt_locus}), but " if bad else ""
                status = "unique"
                out["refine_note"] = (f"{where}read {pin} carries the inverted segment {int(r['start'])}-{int(r['end'])} as one "
                                      f"alignment with no second placement, which places both junctions")
        out["refine_status"] = status
        if status == "mixed" and t in MIXED_DEFERRED:
            # Round 28, item 6a (M137): refine ANNOTATES, the junction graph DECIDES. An INS / REP row with one
            # junction placed uniquely and the other inside a repeat keeps its type and coordinates; the verdict
            # stays `mixed`, `mixed_side` names the unique junction and `mixed_pos` / `refine_tail` hold what the
            # old one-sided rewrite would have written (the fallback when the graph cannot judge the row). The graph
            # offers both the row's two-sided walk and its one-sided form at the unique junction, and a compound
            # with a neighbour: near s1 963873 is an inverted reinsertion 84 bp past the deletion of the same
            # element, whose inner junction's contiguous anchor is the 84 bp spacer, read here as a repeat; rewritten
            # one-sided BEFORE the graph ran, the row could never join the compound walk DEL + INS that its reads
            # carry whole, and the insertion was a BND. The rewrite now follows the decision (graph.decide_table).
            # A mixed DEL stays on the rewrite below: a deletion's two-sided walk and its one-sided form at the
            # unique junction are ONE string within a read's reach (the flank past the deletion is the tail), so the
            # graph has nothing to decide there and refine's placement verdict is the only evidence (M27).
            good = next(x for x in results if x.status == "unique")
            bad = next(x for x in results if x.status == "repeat")
            p = good.refined if good.refined is not None else good.pos
            out["mixed_side"], out["mixed_pos"], out["refine_tail"] = good.side, int(p), good.tail
            out["refine_note"] = (f"junction {bad.side} {bad.pos} lies in a repeat ({bad.alt_locus}), junction {good.side} {p} "
                                  f"is unique: the graph decides between the two-sided walk, its one-sided form at "
                                  f"{good.side} and a compound with a neighbour")
            return out
        if status == "mixed" and t in DEL_TYPES + ("INS_PAIR", "REP_PAIR"):
            # one junction placed uniquely, the other inside a repeat: the reads prove a breakpoint at the unique
            # junction whose far side begins with repeated sequence, nothing more. Reported as that one-sided
            # breakpoint with the deciding read's tail, like a read whose far segment got MAPQ 0 (signals.py).
            # ("INS" joined this tuple in round 22 (M29) for symmetry and left it for the graph in round 28, 6a.)
            good = next(x for x in results if x.status == "unique")
            bad = next(x for x in results if x.status == "repeat")
            p = good.refined if good.refined is not None else good.pos
            out.update(one_sided_rewrite(
                r, good.side, p, good.tail,
                f"{t} {int(r['start'])}-{int(r['end'])}: junction {bad.side} {bad.pos} lies in a repeat ({bad.alt_locus}); "
                f"reported as the one-sided breakpoint {good.side} {p} with the read tail ({len(good.tail)} bp)"))
            return out
        if status not in ("unique", "mixed"):
            return out
        if derived is not None:
            out["refine_note"] = (f"row derived from the replacement {derived[0] + 1}-{derived[1] - 1}: anchors tested at the "
                                  f"replacement's junctions {derived[0]} / {derived[1]}, coordinates from the sequence kept")
            return out
        # apply refined coordinates: each junction that was placed uniquely moves; the other keeps its value
        new_start, new_end = int(r["start"]), int(r["end"])
        refined = {x.side: x.refined for x in results if x.status == "unique" and x.refined is not None}
        if not refined:
            return out
        two_sided = t in DEL_TYPES or t == "REP" or t in ("INV", "INV_JUNCTION", "INV_REPEAT")
        if two_sided and not ("R" in refined and "L" in refined):
            # moving one breakpoint of a two-sided event alone would desynchronise it from the other (micro-homology
            # shifts both ends together); with one side in a repeat the reported coordinates stay as clustered
            return out
        if t in ("INV", "INV_JUNCTION", "INV_REPEAT"):
            # Inversion junctions are placed independently at both ends and, at recombinase / inverted-repeat sites,
            # the two junctions often disagree by a few bases (infant_2 R-M inversion: reads leave at 2894668 joined
            # to 2897941 inverted, reads re-enter at 2897927: 15 bp asymmetry). The reported segment keeps Finddel's
            # outer-edge convention; the refined junction bases are recorded instead of moving POS/END.
            A, B = refined["R"], refined["L"]
            shift = (A + 1 - int(r["start"]), B - 1 - int(r["end"]))
            out["refine_note"] = f"INV junction bases left {A} right {B} (reported {int(r['start'])}-{int(r['end'])}; shift {shift[0]},{shift[1]})"
            if shift != (0, 0):
                out["junction_asym"] = abs(shift[0]) + abs(shift[1])
            return out
        if two_sided:
            A, B = refined["R"], refined["L"]
            if t in DEL_TYPES:
                A, B, hom = self._paired_deletion(contig, results, A, B, size=int(r["end"]) - int(r["start"]) + 1)
                out["homlen"] = hom
            new_start, new_end = A + 1, B - 1
        elif t == "INS":
            # R' = last reference base before the insertion, L' = first base after it. With micro-homology between
            # the insertion ends and the flanks the two sides overlap (L' <= R'); the placement is then ambiguous
            # over HOMLEN bases and the reported position (from the read that spans the whole insertion) is kept.
            A, B = refined.get("R"), refined.get("L")
            if A is not None and B is not None:
                if B == A + 1:
                    new_start = new_end = A
                elif B <= A:
                    out["homlen"] = A - B + 1
                else:
                    new_start = new_end = A          # a few bases missing between the sides: recorded via the shift check
            elif A is not None:
                new_start = new_end = A
        elif t in ("INS_PAIR", "REP_PAIR"):
            # R' = last base before the reads leave, L' = first base where reads re-enter. L' <= R' is a target-site
            # duplication / micro-homology of R' - L' + 1 bases (transposon insertions): reported as HOMLEN, the
            # insertion position stays the R side.
            A, B = refined.get("R"), refined.get("L")
            if A is not None:
                new_start = A
            if t == "INS_PAIR":
                new_end = new_start
                if A is not None and B is not None and B <= A:
                    out["homlen"] = A - B + 1
            elif B is not None:
                new_end = B - 1
        elif t in ("CLIP_R_ONLY", "CLIP_L_ONLY"):
            side = "R" if t == "CLIP_R_ONLY" else "L"
            if side in refined:
                new_start = new_end = refined[side]
        # The guard asks whether refine found the row's junction, NOT where the deletion is written: a deletion
        # moves by the whole micro-homology / tandem array when it is placed canonically (finddel/normalize.py) and
        # that move says nothing about the reads agreeing. Deletions are therefore compared canonically - before
        # this, a homology longer than max_shift made the row `inconsistent` (2026-09-18 open item).
        a0, b0, a1, b1 = int(r["start"]), int(r["end"]), new_start, new_end
        if t in DEL_TYPES and b0 >= a0 and b1 >= a1:
            c0 = canonical_deletion(self._ref, contig, a0, b0)
            c1 = canonical_deletion(self._ref, contig, a1, b1)
            a0, b0, a1, b1 = c0.start, c0.end, c1.start, c1.end
        if abs(a1 - a0) > self.max_shift or abs(b1 - b0) > self.max_shift or new_end < new_start - 1:
            # M218 (2026-12-05): the guard asks whether the reads support THIS record as written, and two placements
            # that spell one haplotype are one record. In an imperfect tandem array (units 80-97 % identical) a gain
            # or loss of whole units can be written at any unit: the row (the placement of the reads that made it)
            # and the deciding read (its own alignment) choose units tens to hundreds of bp apart, and the position
            # test read two spellings of one allele as a disagreement (HG002 chr20-22: 15 Tier1 events written with
            # the right length and position, FILTER REFINE_INCONSISTENT). A placement is therefore no disagreement
            # when every deciding read crosses the ROW's haplotype (the reference with the row's event applied as
            # written) over the stretch that holds both placements, MARGIN bases beyond it on each side, with fewer
            # than LARGE indel bases there (haplotype.crosses, the junction graph's own crossing rule): a read of
            # another allele or of an event of another length, or one that carries the event elsewhere in unique
            # sequence, differs from that haplotype inside the stretch and the row stays `inconsistent`. The extent
            # is the stretch, not the whole read: another event of the same read kilobases away is another row's
            # business (in a diploid genome every read carries some; end to end, 28 of 40 such rows failed only so).
            # The same holds for the `new_end < new_start - 1` clause (a replacement whose reads overlap their two
            # junctions: an insertion with junction homology written as a replacement of a base). The row keeps its
            # own coordinates and ALT - the one spelling the reads were tested on (the reads' placement is two modes,
            # R and L, that no haplotype test covered, and an INS / REP ALT is the allele at the row's position) -
            # and the reads' placement goes to the note.
            fit, tested, why = self._reads_on_row_haplotype(r, contig, t, results, refined)
            if tested and len(fit) == len(tested):
                out["refine_note"] = (f"the deciding read(s) place the junction at {a1}-{b1}, the row at {a0}-{b0}; all "
                                      f"{len(tested)} tested cross the row's haplotype over both placements (M218: one "
                                      f"allele, two spellings): the row's coordinates kept")
                out["refine_start"], out["refine_end"] = int(a1), int(b1)
                return out
            out["refine_status"] = "inconsistent"
            out["refine_note"] = f"the deciding read(s) place the junction at {a1}-{b1}, the row at {a0}-{b0}" + (f" ({why})" if why else "")
            out["refine_start"], out["refine_end"] = int(a1), int(b1)
            return out
        out["start"], out["end"] = new_start, new_end
        if two_sided or t == "REP_PAIR":
            out["size"] = max(new_end - new_start + 1, 0)     # the deleted span follows the refined coordinates
        return out

    def _row_alt(self, r) -> Optional[str]:
        """The inserted sequence of an INS / REP row as the VCF will write it: the exported FASTAs' entry its
        alt_seq pointer names (vcf_out._lookup_seq, M07), else the closest one at the site."""
        from .vcf_out import _seqs_from_fasta, _lookup_seq, _alt_id
        if self._ins_lookup is None:
            seqs, _, by_hash = _seqs_from_fasta(self.ins_fastas) if self.ins_fastas else ({}, {}, {})
            self._ins_lookup = (seqs, by_hash)
        seqs, by_hash = self._ins_lookup
        if not (seqs or by_hash):
            return None
        size = _int0(r.get("ins_size")) or _int0(r.get("size"))
        return _lookup_seq(seqs, str(r["contig"]), int(r["start"]), size, alt_id=_alt_id(r), by_hash=by_hash)

    def _row_haplotype(self, r, contig: str, t: str) -> Optional[str]:
        """The reference with the row's event applied as written, MOLECULE_FLANK bases of reference on each side
        (longer than a read): DEL, the bases start..end removed; INS, the ALT after base start; REP, start..end
        replaced by the ALT. None for a row that writes no complete allele (pairs, clips) or whose ALT is not
        resolvable."""
        s, e, F = int(r["start"]), int(r["end"]), MOLECULE_FLANK
        if t in DEL_TYPES:
            mid, lo, hi = "", s - 1, e
        elif t in ("INS", "REP"):
            mid = self._row_alt(r)
            if not mid:
                return None
            lo, hi = (s, s) if t == "INS" else (s - 1, e)
        else:
            return None
        left, right = self._fetch(contig, lo - F, lo), self._fetch(contig, hi, hi + F)
        if left is None or right is None:
            return None
        return (left + mid.upper() + right).upper()

    def _reads_on_row_haplotype(self, r, contig: str, t: str, results: list, refined: dict):
        """M218: (crossing reads, tested reads, why-not) of a row whose deciding reads place a junction elsewhere.

        The deciding reads are those whose own placement IS the refined position of a junction that was used
        (by_read == refined, every side in `refined`), each with its whole sequence (`JunctionResult.seqs`). The
        stretch is the reference from the earlier of the row's and the reads' last base before the event to the
        later of their first bases after it, on the row's haplotype (`_row_haplotype`) plus the row's material in
        between. A read is TESTED when its alignments to the haplotype (primary and supplementary, either strand)
        reach MARGIN bases past both ends of the stretch; it fits when ONE of them crosses the stretch by
        `haplotype.crosses` (fewer than LARGE inserted + deleted bases inside it). A read that ends inside the
        stretch says nothing about the two spellings and is not tested; a read that reaches across in two pieces
        is tested and fails."""
        deciding = {}
        for x in results:
            if x.side not in refined:
                continue
            for n, p in x.by_read.items():
                if p == refined[x.side] and n not in deciding:
                    deciding[n] = x.seqs.get(n, "")
        if not deciding:
            return {}, {}, "no deciding read"
        hap = self._row_haplotype(r, contig, t)
        if hap is None:
            return {}, {}, f"no haplotype of a {t} row"
        s, e, F = int(r["start"]), int(r["end"]), MOLECULE_FLANK
        lo, hi = (s, s) if t == "INS" else (s - 1, e)      # 0-based: the haplotype is ref[:lo] + material + ref[hi:]
        M = len(hap) - 2 * F
        # the reads' placement as 0-based reference indices: the last base before (R) and the first after (L)
        rr = refined.get("R", lo) - 1
        ll = refined.get("L", rr + 2) - 1
        left, right = min(lo - 1, rr), max(hi, ll)          # 0-based reference: the stretch's outer kept bases
        wl, wr = F - (lo - left), F + M + (right - hi)      # on the haplotype
        wl, wr = max(wl - MARGIN, 0), min(wr + MARGIN, len(hap))
        idx = mappy.Aligner(seq=hap, preset=platform.active().map_preset, n_threads=1)
        fit, tested = {}, {}
        for n, q in deciding.items():
            if not q:
                continue
            hits = [h for h in idx.map(q.upper()) if h.is_primary]
            if not hits or min(h.r_st for h in hits) > wl or max(h.r_en for h in hits) < wr:
                continue
            tested[n] = q
            for h in hits:
                if crosses(h.r_st, h.r_en, h.cigar_str, wl, margin=0, margin_r=wr - wl):
                    fit[n] = (h.r_st, h.r_en, h.cigar_str, h.strand)
                    break
        if not tested:
            return {}, {}, f"none of {len(deciding)} deciding read(s) reaches across both placements"
        if len(fit) == len(tested):
            return fit, tested, ""
        return fit, tested, (f"{len(fit)} of {len(tested)} deciding read(s) cross the row's haplotype over both "
                             f"placements")

    def _paired_deletion(self, contig: str, results: list, A: int, B: int, size: Optional[int] = None):
        """Leftmost (A, B, HOMLEN) of a deletion from reads that placed BOTH junctions. A CIGAR carrier gives the
        left-aligned pair (A, B), a split read the right-aligned (A + k, B + k) inside a k bp junction homology; the
        modes of the two sides taken over different reads can combine one read's A with another's B + k (543_C DEL_8:
        9,616 bp reported as 9,662 with HOMLEN 0 once the L side followed the split reads). Each read's own pair is
        normalized leftmost first, then the most common pair wins (ties: the first read tested).

        Without a common read (grid long seed 1, 100 kb deletion: the R junction decided by clip reads placed at
        A + 1, the L junction by other clip reads placed at B, 1 bp of junction homology -> 297295-397293 =
        99,999 bp), the deletion's SIZE is kept: it is a read-level quantity (the split / CIGAR gap of the reads
        that made the row), and two independently refined ends may only differ from it by the junction homology.
        The R mode anchors the interval, B follows from the size, and the pair is normalized leftmost; when the L
        mode is further than the homology from that B the modes are used as before (the shift guard reports it)."""
        R = next((x.by_read for x in results if x.side == "R"), {}); L = next((x.by_read for x in results if x.side == "L"), {})
        pairs = [self._leftmost_deletion(contig, R[n], L[n])[:2] for n in R if n in L]
        if pairs:
            counts = {}
            for pr in pairs:
                counts[pr] = counts.get(pr, 0) + 1
            best = max(counts.values())
            A, B = next(pr for pr in pairs if counts[pr] == best)
        elif size is not None:
            a0, b0, hom = self._leftmost_deletion(contig, A, A + size + 1)
            if abs(B - (A + size + 1)) <= hom:
                return a0, b0, hom
        return self._leftmost_deletion(contig, A, B)

    def _leftmost_deletion(self, contig: str, A: int, B: int):
        """A = last kept base, B = first kept base (1-based). Shift the deleted interval to its leftmost equivalent
        placement and return (A, B, HOMLEN)."""
        L = self._len[contig]
        seq = lambda p: self.fa.fetch(contig, p - 1, p) if 1 <= p <= L else ""
        left = 0
        while A - left >= 1 and B - 1 - left >= 1 and seq(A - left) == seq(B - 1 - left) and left < 5000:
            left += 1
        right = 0
        while A + 1 + right <= L and B + right <= L and seq(A + 1 + right) == seq(B + right) and right < 5000:
            right += 1
        return A - left, B - left, left + right


INCONSISTENT = "inconsistent"
ONE_SIDED_TYPES = ("CLIP_R_ONLY", "CLIP_L_ONLY")
# every row whose reads can be checked against the reference: a record has to be the better explanation of
# its own reads than the reference is
CHECKED_TYPES = ONE_SIDED_TYPES + DEL_TYPES + ("REP", "INS", "INV", "DUP")


def _event_allele(fa, contig: str, s: int, e: int, kind: str, W: int, near: int, ins: Optional[str] = None):
    """The sequence a read would have if the event [s, e] were real, over a window of W bases on each side.

    Built from at most three pieces so the work never grows with the event: a read cannot span an event longer
    than itself, so for those only the junction the row sits at (`near`) is reconstructed. A 348 kb deletion
    therefore costs the same alignment as a 300 bp one. An INS / REP allele needs its inserted sequence (`ins`,
    resolved from the exported FASTAs by the row's alt_seq pointer; M54, round 22 - before, a replacement's
    inserted sequence was not in the table and a satellite clip of one was never caught); without it, None."""
    clen = fa.get_reference_length(contig)
    left = fa.fetch(contig, max(s - 1 - W, 0), s - 1).upper()        # up to W bases before the event
    right = fa.fetch(contig, min(e, clen), min(e + W, clen)).upper()  # up to W bases after it
    if kind in DEL_TYPES:
        return left + right
    if kind in ("INV", "INV_JUNCTION"):
        span = e - s + 1
        if span <= 2 * W:
            return left + fa.fetch(contig, s - 1, e).upper().translate(RC)[::-1] + right
        if abs(s - near) <= abs(e - near):            # the row sits at the left junction
            return left + fa.fetch(contig, max(e - W, s - 1), e).upper().translate(RC)[::-1]
        return fa.fetch(contig, s - 1, min(s - 1 + W, e)).upper().translate(RC)[::-1] + right
    if kind == "INS" and ins:
        # an insertion sits AFTER base s: the left piece runs through s, the right piece starts at s + 1
        left = fa.fetch(contig, max(s - W, 0), s).upper()
        right = fa.fetch(contig, min(s, clen), min(s + W, clen)).upper()
        if len(ins) <= 2 * W:
            return left + ins.upper() + right
        return left + ins[:W].upper() if abs(s - near) <= abs(e - near) else ins[-W:].upper() + right
    if kind == "REP" and ins:
        if len(ins) <= 2 * W:
            return left + ins.upper() + right
        return left + ins[:W].upper() if abs(s - near) <= abs(e - near) else ins[-W:].upper() + right
    return None


def one_sided_rewrite(r, side: str, p: int, tail: str, note: str, reads: Optional[list] = None,
                      idents: Optional[list] = None) -> dict:
    """A two-sided row reported as the ONE-SIDED breakpoint at its junction `side`: CLIP_R_ONLY at p (1-based,
    the last aligned base) or CLIP_L_ONLY at p (the first aligned base), size = the known tail, refine_status
    `one_sided`, the tail written for the VCF's BND. Shared by refine_row (the other junction lies in a repeat)
    and the junction graph (the other junction has no reads of its own, graph_status `demoted`): one rewrite, so
    the two cannot drift apart.

    The record's support is the reads crossing the junction it is reported at. `reads` (names) and `idents` (their
    identities, same order, None = unknown) are those reads when the caller has counted them: the graph passes the
    reads that chose the demoted walk across that junction (graph_support's own set, the one crossing definition of
    haplotype.crosses / walk_support), so SUPPORT, SUPPORT_L / SUPPORT_R, the read list and ID_MEDIAN / ID_MIN /
    ID_MAX are that junction's (M173's sibling M171, 2026-10-14: the demoted record kept the two-sided row's UNION,
    SUPPORT 18 beside GRAPH_SUPPORT 4, and the VCF's AF for a BND divides that union by the reference at one point).
    Without `reads` the row's own support stands (refine_row's mixed case: the deciding reads carry both junctions)."""
    from .molecules import MAX_READ_NAMES
    sup = int(r["support"]) if r.get("support") is not None and not pd.isna(r.get("support")) else 0
    out = {"type": "CLIP_R_ONLY" if side == "R" else "CLIP_L_ONLY", "start": p, "end": p,
           "size": len(tail), "ins_size": len(tail),
           "refine_tail": tail, "refine_status": "one_sided", "refine_note": note}
    if reads is not None:
        sup = len(reads)
        out["support"] = sup
        out["reads"] = ",".join(list(reads)[:MAX_READ_NAMES])
        vals = sorted(float(x) for x in (idents or []) if x is not None)
        if vals:
            out["id_median"] = round(vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2, 4)
            out["id_min"], out["id_max"] = round(vals[0], 4), round(vals[-1], 4)
    out["support_l"], out["support_r"] = (sup, 0) if side == "R" else (0, sup)
    return out


def _net_molecule(fa, contig: str, df: pd.DataFrame, j, ins: str):
    """The molecule of a NET insertion row (M213): (0-based start, 0-based end, allele) of the one edit that turns the
    reference into what the reads carry, or None when the row is no such row or its columns do not spell one.

    haplotype._merge_array_departures writes several departures of one array (insertions separated by array sequence,
    the spacers) as ONE insertion: the record is the net change, its ALT the departures' payloads joined, its POS the
    first departure. That is the claim (M67's convention), not the molecule: the reads carry payload | spacer | payload
    between the outer anchors, and as a string the record's edit differs from it by the spacers moved across the
    payloads, exact only in an array of identical units. Fitted with the record's edit, the row's own reads paid that
    difference on top of their own (HG002 chr22 INS 31019812, 124 + 292 bp around an 84 bp spacer, 26 reads: 369-391
    edits against budgets of 359-375, own_crossing_fits 0 / 0, `graph_unsupported`; the same reads against the
    molecule 302-336). The walk the reads are asked about is the molecule; the record stays the net claim.

    Read from the row as written: `junction_r` / `junction_l` are the outer anchors (the last base before and the
    first base after the material, 1-based), `path` names the pieces between them. Only the plain case is rebuilt:
    two or more novel pieces whose lengths add up to the ALT, separated by reference pieces of this contig in
    forward order inside the anchors (the spacers, fetched from the reference). Anything else (a repeat or diverged
    block inside, a re-voted ALT of another length, a table without the columns) keeps the record's edit."""
    if "path" not in df.columns or "junction_r" not in df.columns or "junction_l" not in df.columns:
        return None
    path, jr, jl = df.at[j, "path"], pd.to_numeric(df.at[j, "junction_r"], errors="coerce"), pd.to_numeric(df.at[j, "junction_l"], errors="coerce")
    if not isinstance(path, str) or not path or pd.isna(jr) or pd.isna(jl):
        return None
    jr, jl = int(jr), int(jl)
    if jl - jr < 2:
        return None
    parts, inside, used, n_novel, last = [], False, 0, 0, jr
    for piece in path.split("|"):
        f = piece.split(":")
        if f[0] == "novel" and len(f) == 2 and f[1].isdigit():
            if inside:
                n = int(f[1]); parts.append(ins[used:used + n]); used += n; n_novel += 1
            continue
        if f[0] != "ref" or len(f) != 4 or f[1] != contig or f[3] != "+" or f[2].count("-") != 1:
            if inside:
                return None                                   # a repeat / diverged / foreign block inside the material
            continue
        a, b = f[2].split("-")
        if not (a.isdigit() and b.isdigit()):
            return None
        a, b = int(a), int(b)
        if not inside:
            inside = b == jr
            continue
        if a == jl:
            if n_novel < 2 or used != len(ins):
                return None
            return jr, jl - 1, "".join(parts)
        if not (last < a <= b < jl):
            return None
        parts.append(fa.fetch(contig, a - 1, b).upper()); last = b
    return None


def _event_piece(fa, contig: str, df: pd.DataFrame, j, ins_of):
    """A called event as the ONE edit it makes to the reference: (0-based start, 0-based end, allele), the bases
    [start, end) replaced by `allele`. DEL: the interval and nothing; INS: an empty interval after base `start`
    (1-based start = the base before the insertion) and the insert; REP: the interval and the insert; INV: the
    interval and its reverse complement; DUP: the interval and two copies of it. None for a type that is no
    single edit (clips, pairs, cross-contig rows) or an INS / REP whose insert is not resolvable. Shared by
    finddel/graph.py (the junction graph's walks) and its allele index, so the builders cannot drift apart."""
    t = str(df.at[j, "type"])
    s, e = int(df.at[j, "start"]), int(df.at[j, "end"])
    if t in DEL_TYPES:
        return s - 1, e, ""
    if t == "INS":
        ins = ins_of(j)
        if not ins:
            return None
        return _net_molecule(fa, contig, df, j, ins.upper()) or (s, s, ins.upper())
    if t == "REP":
        ins = ins_of(j)
        return (s - 1, e, ins.upper()) if ins else None
    if t in ("INV", "INV_JUNCTION"):
        return s - 1, e, fa.fetch(contig, s - 1, e).upper().translate(RC)[::-1]
    if t == "DUP":
        unit = fa.fetch(contig, s - 1, e).upper()
        return s - 1, e, unit + unit
    return None


def _ins_resolver(df: pd.DataFrame, ins_fastas, extra_seqs=None):
    """A closure resolving a row's inserted sequence from the exported FASTAs by its alt_seq pointer (M07/M54).
    `extra_seqs` ({alt_id: sequence}) overlays sequences written by an earlier refine pass (M67), which are in no
    exported FASTA yet."""
    from .vcf_out import _seqs_from_fasta, _lookup_seq, _alt_id
    ins_seqs, _, by_hash = _seqs_from_fasta(ins_fastas) if ins_fastas else ({}, {}, {})
    if extra_seqs:
        by_hash = dict(by_hash); by_hash.update(extra_seqs)

    def _ins_of(j) -> Optional[str]:
        t = str(df.at[j, "type"])
        if t not in ("INS", "REP", "FOREIGN"):
            return None
        if not (ins_seqs or by_hash):
            return None
        if t == "FOREIGN":                     # a foreign walk is found by its pointer only (it has no size)
            return by_hash.get(_alt_id(df.loc[j]))
        size = df.at[j, "ins_size"] if "ins_size" in df.columns and pd.notna(df.at[j, "ins_size"]) else df.at[j, "size"]
        return _lookup_seq(ins_seqs, str(df.at[j, "contig"]), int(df.at[j, "start"]), int(size or 0),
                           alt_id=_alt_id(df.loc[j]), by_hash=by_hash)
    return _ins_of


_OP_MIN = 20            # I/D operations the pass reads from an alignment; smaller ones are routine indel noise
_ARRAY_COPY_ID = 0.8    # spacer-in-payload identity: measured band on HG002 chr20-22 (a spacer that is more of
                        # the same array scores 0.85-0.99 against the inserted units, unrelated reference 0.5-0.6)
_SPAN_MARGIN = 100      # a read sizes the variant region only when its one alignment reaches this far past it
def _alignment_ops(a, lo: int, hi: int):
    """The I/D operations >= _OP_MIN of one alignment whose 0-based reference position lies in [lo, hi]:
    (ref_pos, signed_len, q_start, q_end). For a D the query does not advance (q_start == q_end).
    Precondition: `a` is a primary alignment (hard clips, op 5, are not handled - every caller filters
    is_supplementary before asking)."""
    pos, q, out = a.reference_start, 0, []
    for op, ln in a.cigartuples:
        if op in (0, 7, 8):
            pos += ln; q += ln
        elif op == 3:
            pos += ln
        elif op == 2:
            if lo <= pos <= hi and ln >= _OP_MIN and alignment_junction_is_read(a, q):
                out.append((pos, -ln, q, q))
            pos += ln
        elif op == 1:
            if (lo <= pos <= hi and ln >= _OP_MIN and alignment_junction_is_read(a, q)
                    and alignment_junction_is_read(a, q + ln)):
                out.append((pos, ln, q, q + ln))      # an op next to an unread stretch is no operation (ont only)
            q += ln
        elif op == 4:
            q += ln
    return out


def _op_matches(op, prof, pos_tol: int = 50) -> bool:
    """One partial read's operation matches an operation of a profile: same sign, position within `pos_tol`,
    length within max(10, 20 %)."""
    p, ln = op[0], op[1]
    for q, lm, *_ in prof:
        if (ln > 0) == (lm > 0) and abs(p - q) <= pos_tol and abs(abs(ln) - abs(lm)) <= max(10, 0.2 * max(abs(ln), abs(lm))):
            return True
    return False


HAP_GROUP = "hap_group"


def _row_ops(df: pd.DataFrame, i) -> list:
    """The I/D operations a read carrying row i's event shows in its alignment, in `_alignment_ops` terms
    (0-based reference position, signed length): a deletion is one D at its first deleted base, an insertion one I
    after base `start`, a replacement a D and an I at the same place."""
    t = str(df.at[i, "type"])
    s, e = int(df.at[i, "start"]), int(df.at[i, "end"])
    ins = int(df.at[i, "ins_size"]) if "ins_size" in df.columns and pd.notna(df.at[i, "ins_size"]) else 0
    if t in DEL_TYPES:
        return [(s - 1, -(e - s + 1))]
    if t == "INS":
        return [(s, ins or int(df.at[i, "size"]))]
    if t == "REP":
        return [(s - 1, -(e - s + 1)), (s - 1, ins)]
    return []


def _spans_row(a, df: pd.DataFrame, j, margin: int = _SPAN_MARGIN) -> bool:
    """One primary alignment reaches `margin` bases past both ends of row j's interval."""
    return a.reference_start + 1 <= int(df.at[j, "start"]) - margin and a.reference_end >= int(df.at[j, "end"]) + margin


def _carries_row(a, df: pd.DataFrame, j, pos_tol: int = 50) -> bool:
    """The alignment holds every operation of row j (position within pos_tol, length within max(10, 20 %)). A
    replacement's insert may be written by the aligner at either end of the replaced interval (D then I at `end`,
    or I then D at `start`): both placements count (code review 2026-10-03)."""
    s, e = int(df.at[j, "start"]), int(df.at[j, "end"])
    ops = _alignment_ops(a, max(s - 1 - pos_tol - 10, 0), e + pos_tol + 10)
    want = _row_ops(df, j)
    if str(df.at[j, "type"]) == "REP":
        d_op, i_op = want
        return _op_matches(d_op, ops, pos_tol=pos_tol) and (_op_matches(i_op, ops, pos_tol=pos_tol)
                                                              or _op_matches((e, i_op[1]), ops, pos_tol=pos_tol))
    return all(_op_matches(op, ops, pos_tol=pos_tol) for op in want)


def refine_table(table: str, ref_fasta: str, bam_path: str, out_path: str, threads: int = 1, **kw) -> pd.DataFrame:
    ins_fastas = kw.pop("ins_fastas", None)          # the table passes' (the graph, the linker, canonical_placement) and the per-row Refiner's (M218)
    kw["ins_fastas"] = ins_fastas
    min_support = kw.pop("min_support", 2)
    pool = kw.pop("pool", None)                      # the read pool of the linker's M145 context test (link_walks)
    from .candidates import load_candidates
    from .tandem import require_trf
    require_trf()                                    # annotate_tandem runs TRF last: fail before the work, not after
    df = load_candidates(table)                      # name columns str: a numeric contig must match the reference's
    if not len(df):
        df.to_csv(out_path, sep="\t", index=False)
        return df
    idx = mappy.Aligner(ref_fasta, preset=platform.active().map_preset, extra_flags=MM_F_ALL_CHAINS, best_n=1000)
    rows = list(df.to_dict("records"))
    if threads > 1 and len(rows) > 200:
        import multiprocessing as mp
        indexed = list(enumerate(rows))
        chunks = [indexed[i::threads] for i in range(threads)]
        # `workers`, not `pool`: `pool` is the read pool handed to link_walks below. Rebinding it here (4a2c8c0 to this
        # fix) gave the linker the finished multiprocessing pool whenever > 200 rows ran on > 1 thread, and the first
        # material junction to reach overlap_is_shared died with TypeError: 'Pool' object is not iterable (2026-11-16,
        # sludge_wwtp wwtp_slu3_1263_C, 314 candidates: no refined.tsv, no VCF).
        with mp.get_context("fork").Pool(threads, initializer=_init_worker, initargs=(ref_fasta, bam_path, kw, idx)) as workers:
            results = workers.map(_work, chunks)
        upd = {}
        for part in results:
            upd.update(part)
    else:
        rf = Refiner(ref_fasta, bam_path, idx=idx, **kw)
        upd = {i: rf.refine_row(r) for i, r in _by_contig(list(enumerate(rows)))}
    for col in ("refine_read", "refine_status", "refine_reads_tested", "refine_alt_locus", "refine_alt_contigs", "homlen", "orig_start", "orig_end", "refine_note", "junction_asym", "refine_tail", "refine_start", "refine_end", "junction_ids", "mixed_side", "mixed_pos"):
        df[col] = [upd[i].get(col, "") for i in range(len(rows))]
    for col in ("start", "end", "size", "type", "ins_size", "support_l", "support_r"):
        if col not in df.columns:
            continue
        vals = [upd[i].get(col) for i in range(len(rows))]
        df[col] = [v if v is not None else o for v, o in zip(vals, df[col])]
    # the read-threaded junction graph (finddel/graph.py): every record of a site is a walk, every read a path, the
    # records that stand are the smallest set of walks explaining every read, each walk carried at every one of
    # its junctions (the one decision; it replaced explained_one_sided, the shadow haplotype competition,
    # arbitrate_inconsistent (M64), merge_partial_operations (M67) and link_compound_haplotypes (M78): the
    # haplotype-first series, 2026-10-05)
    from .graph import decide_table
    df = decide_table(df, ref_fasta, bam_path, ins_fastas=ins_fastas, min_support=min_support, threads=threads)
    # host segments longer than the reads: two read-verified junctions that bound one segment are one insertion (or
    # one inversion in place); source verdict of every host-derived insertion (finddel/translocation.py)
    from .translocation import link_walks
    from .pair import RefIndex
    df = link_walks(df, ref_fasta, min_support=min_support, bam_path=bam_path, ins_fastas=ins_fastas,
                    ref_index=RefIndex(ref_fasta, all_chains=idx), pool=pool)
    df = canonical_deletions(df, ref_fasta)
    df = canonical_inversions(df, ref_fasta)
    df = empty_replacements(df)
    from .haplotype import canonical_placement
    df = canonical_placement(df, ref_fasta, ins_fastas=ins_fastas, out_fasta=out_path + ".ins.fa" if out_path else None)
    df = annotate_tandem(df, ref_fasta)
    df.to_csv(out_path, sep="\t", index=False)
    return df


def empty_replacements(df: pd.DataFrame) -> pd.DataFrame:
    """A replacement whose refined interval is empty is the insertion it is. A walk's consensus can end a few bases
    off its junction and describe a short replacement (stress_circle s3 86372: REP 86371-86372 by 1,999 bp); refine
    pins each junction where the reads put it, and when the R junction is the base before the L junction nothing is
    replaced (start 86373 > end 86372, a record vcf_out drops). Written as an INS after `end` with the same insert."""
    if not len(df) or "type" not in df.columns:
        return df
    m = (df["type"].astype(str) == "REP") & (pd.to_numeric(df["end"], errors="coerce") < pd.to_numeric(df["start"], errors="coerce"))
    for i in df.index[m]:
        e = int(df.at[i, "end"])
        ins = df.at[i, "ins_size"]
        df.at[i, "type"] = "INS"
        df.at[i, "start"] = df.at[i, "end"] = e
        df.at[i, "size"] = ins
        note = "the refined replaced interval is empty: an insertion after the R junction"
        if "refine_note" in df.columns:
            prev = df.at[i, "refine_note"]
            df.at[i, "refine_note"] = f"{prev}; {note}" if isinstance(prev, str) and prev else note
    return df


def annotate_tandem(df: pd.DataFrame, ref_fasta: str) -> pd.DataFrame:
    """Is the event in a tandem repeat? The tandem repeats (with any higher-order repeat) at every row's
    breakpoints, at the row's FINAL placement - after canonical_deletions / canonical_placement, which move
    array events to the array start (shuai, 2026-09-30: refine decides it, the VCF reports it as INFO
    TANDEM_REPEAT). Column `tandem_repeat`: comma list of start-end:unit:copies:identity (finddel/tandem.annotate).
    Information only: no row is dropped or moved."""
    from .tandem import annotate
    col = [""] * len(df)
    if not len(df) or "start" not in df.columns:
        df["tandem_repeat"] = col
        return df
    fa = pysam.FastaFile(ref_fasta)
    refs = set(fa.references)
    ref = RefSeq(fa)
    order = sorted(range(len(df)), key=lambda k: str(df.at[df.index[k], "contig"]))
    for k in order:
        i = df.index[k]
        c = str(df.at[i, "contig"])
        try:
            s0, e0 = int(df.at[i, "start"]), int(df.at[i, "end"])
        except (TypeError, ValueError):
            continue
        if c not in refs:
            continue
        col[k] = ",".join(annotate(ref.seq(c), [s0] + ([e0] if e0 > s0 else [])))
    df["tandem_repeat"] = col
    n = sum(1 for t in col if t)
    if n:
        print(f"refine: {n} row(s) at a tandem repeat", file=sys.stderr)
    return df


def _copy_within(a: str, b: str) -> float:
    """Identity of the shorter sequence's best placement inside the longer (edlib HW), bounded by the band
    _ARRAY_COPY_ID (haplotype.py carries the same function for its array rule and canonical_insertion's probe)."""
    import edlib
    if not a or not b:
        return 1.0 if not a else 0.0
    if len(a) > len(b):
        a, b = b, a
    k = int(len(a) * (1.0 - _ARRAY_COPY_ID)) + 1
    d = edlib.align(a.upper(), b.upper(), mode="HW", k=k)["editDistance"]
    return 0.0 if d < 0 else 1.0 - d / len(a)


def canonical_deletions(df: pd.DataFrame, ref_fasta: str) -> pd.DataFrame:
    """Write every deletion at its canonical placement, refined or not (finddel/normalize.py).

    This is the last thing refine does: the stages before it work with the coordinates the reads carry (that is
    where the junctions are, and where the reads that explain a row are found), the output carries the placement
    the reference leaves no choice about - what `bcftools norm` does to a VCF, extended to a deleted block that is
    a block of a tandem array. HOMLEN is then the homology at the reported placement and ARRAY names the array.
    ORIG_POS keeps the reads' own placement."""
    if not len(df) or "type" not in df.columns:
        return df
    ref = RefSeq(pysam.FastaFile(ref_fasta))
    homlen = list(df["homlen"]) if "homlen" in df.columns else [""] * len(df)
    array = list(df["array"]) if "array" in df.columns else [""] * len(df)
    starts, ends = list(df["start"]), list(df["end"])
    moved = 0
    order = sorted(range(len(df)), key=lambda k: str(df.at[df.index[k], "contig"]))
    for k in order:
        i = df.index[k]
        if str(df.at[i, "type"]) not in DEL_TYPES:
            continue
        try:
            s0, e0 = int(starts[k]), int(ends[k])
        except (TypeError, ValueError):
            continue
        if e0 < s0:
            continue
        can = canonical_deletion(ref, str(df.at[i, "contig"]), s0, e0)
        homlen[k] = can.homlen
        if can.array is not None:
            array[k] = can.array_note
        if (can.start, can.end) != (s0, e0):
            starts[k], ends[k] = can.start, can.end
            moved += 1
    df["start"], df["end"], df["homlen"], df["array"] = starts, ends, homlen, array
    if moved:
        print(f"refine: {moved} deletion(s) written at their leftmost placement", file=sys.stderr)
    return df


def canonical_inversions(df: pd.DataFrame, ref_fasta: str) -> pd.DataFrame:
    """Write every inversion at its canonical placement (finddel/normalize.py `canonical_inversion`, round 28 5a) and
    fold the rows that then claim the same inverted interval into one (M160: an inversion inside an inverted repeat
    reached the VCF twice, once at the repeat's outer edges and once at its inner edges, from the same reads). HOMLEN
    is the inverted repeat slid over; ORIG_POS keeps the reads' placement. The folded row keeps the identity of the
    row the pipeline PRINTS, the union of the read names and the support counted on distinct names: this pass runs
    after the junction graph, so one placement may already be `graph_duplicate` / `graph_unsupported` (a verdict
    `finddel vcf` drops), and the fold merges placements INTO the printed row, never the reverse - a row no chosen walk
    holds is folded into a printed one, whatever its read count (the first version kept the larger support, and when
    that row was the dropped one the inversion vanished from the VCF). Among printed rows, or when none is printed,
    the better-supported row is kept. Columns are rewritten whole, as canonical_deletions does: a cell-wise int into
    a column of "" is refused by a string dtype."""
    if not len(df) or "type" not in df.columns:
        return df
    inv = [k for k in range(len(df)) if str(df.iat[k, df.columns.get_loc("type")]) == "INV"]
    if not inv:
        return df
    from .vcf_out import _REFINE_DROPPED
    ref = RefSeq(pysam.FastaFile(ref_fasta))
    cols = {c: list(df[c]) if c in df.columns else [""] * len(df)
            for c in ("start", "end", "size", "homlen", "status", "reads", "support", "orig_start", "orig_end",
                      "refine_status", "graph_status")}

    def printed(k) -> bool:
        rs, gs = str(cols["refine_status"][k]), str(cols["graph_status"][k])
        return rs not in _REFINE_DROPPED and gs in ("selected", "untested", "", "nan")
    contig = list(df["contig"].astype(str))
    moved = 0
    for k in sorted(inv, key=lambda k: contig[k]):
        try:
            s0, e0 = int(cols["start"][k]), int(cols["end"][k])
        except (TypeError, ValueError):
            continue
        if e0 < s0:
            continue
        can = canonical_inversion(ref, contig[k], s0, e0)
        cols["homlen"][k] = can.homlen
        if (can.start, can.end) != (s0, e0):
            if "orig_start" in df.columns and _blank(cols["orig_start"][k]):
                cols["orig_start"][k], cols["orig_end"][k] = s0, e0
            cols["start"][k], cols["end"][k], cols["size"][k] = can.start, can.end, can.end - can.start + 1
            moved += 1
    # one inverted interval, one row
    by_key: dict = {}
    for k in inv:
        try:
            by_key.setdefault((contig[k], int(cols["start"][k]), int(cols["end"][k])), []).append(k)
        except (TypeError, ValueError):
            continue
    drop = []
    for rows in by_key.values():
        if len(rows) < 2:
            continue
        rows.sort(key=lambda k: (not printed(k), -_int0(cols["support"][k])))
        keep, others = rows[0], rows[1:]
        own = _names_of(cols["reads"][keep])
        names = set(own)
        for j in others:
            names |= set(_names_of(cols["reads"][j]))
        if len(names) > len(own):
            cols["reads"][keep] = ",".join(sorted(names))
        cols["support"][keep] = max(_int0(cols["support"][keep]), len(names))
        cols["status"][keep] = (f"{cols['status'][keep]}; {len(others)} other placement(s) of this inversion inside its "
                                f"inverted repeat ({_int0(cols['homlen'][keep])} bp) folded into it")
        drop += others
    for c, vals in cols.items():
        if c in df.columns or c in ("homlen", "status"):
            df[c] = vals
    if drop:
        df = df.drop(index=[df.index[k] for k in drop]).reset_index(drop=True)
    if moved or drop:
        print(f"refine: {moved} inversion(s) written at their outermost placement, {len(drop)} folded", file=sys.stderr)
    return df


def _blank(x) -> bool:
    return x is None or (isinstance(x, str) and x == "") or (isinstance(x, float) and math.isnan(x))


def _int0(x) -> int:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0


def _names_of(x) -> list:
    return [] if _blank(x) else [n for n in str(x).split(",") if n and n != "nan"]


_worker: Optional[Refiner] = None


def _init_worker(ref_fasta, bam_path, kw, idx):
    global _worker
    _worker = Refiner(ref_fasta, bam_path, idx=idx, **kw)


def _by_contig(chunk_with_index):
    """The rows of one chunk, contig by contig. Refining a row is independent of the order, and the canonical
    placement of a deletion reads its whole contig (finddel/normalize.py): with the round-robin chunks below a
    worker sees the contigs interleaved and would refetch one per row (code review, 2026-09-19)."""
    return sorted(chunk_with_index, key=lambda kv: str(kv[1].get("contig", "")))


def _work(chunk_with_index):
    return {i: _worker.refine_row(r) for i, r in _by_contig(chunk_with_index)}
