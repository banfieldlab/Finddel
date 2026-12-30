"""Where an indel is written when the reference leaves the placement open.

A deletion has a position only as far as the sequence around it allows. Two mechanisms, both properties of the
reference alone:

1. Micro-homology. [s, e] and [s - 1, e - 1] remove the same bases whenever ref[s-1] == ref[e], so the deletion has
   HOMLEN + 1 equivalent placements. VCF (and `bcftools norm`) write the leftmost one.

2. A tandem array. When the deleted block is itself periodic and the reference keeps that period around it, the
   block may be taken from any unit of the array. If the block is a whole number of units, mechanism 1 already
   reaches the array's first base. If it is not, no read decides the remaining sub-unit phase either: in a
   periodic region the aligner can trade an indel error ANYWHERE in the array against the gap, so the gap wanders
   with the read's own errors. Grid v3 seed 1 (2026-09-19) is the clean case: one simulated 300 bp deletion inside
   a 60 bp x 60 array is written by minimap2 as 299, 301 or 302 bases at 17 different offsets spread over 3.3 kb,
   one offset per read, and not one read reports 300. Finddel clustered those by position and reported up to four
   deletions of one event. Such a block is written at the array's first base.

Two bases are only ever the same base when both are known: no walk here crosses an N, and a block containing one
is not an array. An assembly gap is a run of hundreds of identical unknown characters, and without that rule a
deletion beside a scaffold gap would be moved to the far end of the gap (code review, 2026-09-19).

Used twice, and it must be the same rule in both places: `candidates.py` groups deletion placements by their
canonical interval (the offset the aligner chose is not evidence), `refine.py` writes every deletion, refined or
not, at its canonical placement.

The same freedom belongs to an insertion (`insert_at`, 2026-09-21), and there it changes the SEQUENCE: the insert
written at another offset of the same micro-homology is a rotation of the same bases, which is what separates the
alleles of a site. `repeat_block` is the third case, where not the position but the SIZE of a deletion is open:
inside a tandem array a read that does not reach past the array can be written at any copy, and the aligner gives
it the shortest gap.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

BLOCK = 4096          # bases compared per slice: a base-by-base Python walk over a long low-complexity run costs
                      # seconds (a 2 Mb homopolymer took 3.7 s per call), a slice comparison of the same run ms


@dataclass
class Canonical:
    """start, end: the leftmost equivalent placement (1-based closed, the deleted interval).
    homlen: micro-homology AT THAT PLACEMENT, i.e. how far the interval could slide back to the right.
    array: (span start, span end, unit length) when the deleted block is a block of a tandem array."""
    start: int
    end: int
    homlen: int
    array: Optional[tuple[int, int, int]] = None

    @property
    def array_note(self) -> str:
        return "" if self.array is None else f"{self.array[0]}-{self.array[1]}:{self.array[2]}"


def smallest_period(s: str) -> int:
    """The smallest p with s[i] == s[i + p] for every i where both exist (KMP failure function).

    len(s) when the string has no repetition: p == len(s) means `s` is not a block of any shorter unit."""
    n = len(s)
    if n == 0:
        return 0
    f = [0] * (n + 1)
    k = 0
    for i in range(1, n):
        while k and s[i] != s[k]:
            k = f[k]
        if s[i] == s[k]:
            k += 1
        f[i + 1] = k
    return n - f[n]


class RefSeq:
    """Contig sequences of a pysam FastaFile, kept in memory for the walks below (a fetch per base is two orders
    of magnitude slower). At most `keep` contigs are held, so callers walk a table contig by contig."""

    def __init__(self, fa, keep: int = 2):
        self.fa = fa
        self.keep = keep
        self._seqs: dict[str, str] = {}
        self._order: list[str] = []

    def seq(self, contig: str) -> str:
        s = self._seqs.get(contig)
        if s is None:
            s = self.fa.fetch(contig).upper()
            self._seqs[contig] = s
            self._order.append(contig)
            while len(self._order) > self.keep:
                self._seqs.pop(self._order.pop(0), None)
        return s


def _common_suffix(seq: str, i: int, j: int) -> int:
    """Length of the longest common suffix of seq[:i] and seq[:j] that contains no N (0-based ends)."""
    k, limit = 0, min(i, j)
    while k < limit:
        b = min(BLOCK, limit - k)
        left, right = seq[i - k - b:i - k], seq[j - k - b:j - k]
        if left == right and "N" not in left:
            k += b
            continue
        while k < limit and seq[i - k - 1] == seq[j - k - 1] != "N":   # inside the differing block
            k += 1
        return k
    return k


def _common_prefix(seq: str, i: int, j: int) -> int:
    """Length of the longest common prefix of seq[i:] and seq[j:] that contains no N (0-based starts)."""
    n = len(seq)
    k, limit = 0, n - max(i, j)
    while k < limit:
        b = min(BLOCK, limit - k)
        left, right = seq[i + k:i + k + b], seq[j + k:j + k + b]
        if left == right and "N" not in left:
            k += b
            continue
        while k < limit and seq[i + k] == seq[j + k] != "N":
            k += 1
        return k
    return k


def _periodic_span(seq: str, start: int, end: int, period: int) -> tuple[int, int]:
    """The maximal [A, B] containing [start, end] over which `seq` is `period`-periodic (1-based closed)."""
    a = start - _common_suffix(seq, start - 1, start - 1 + period)
    b = end + _common_prefix(seq, end, end - period)
    return max(a, 1), min(b, len(seq))


def _array_at(seq: str, s: int, e: int) -> Optional[tuple[int, int, int]]:
    """The tandem array the deleted block [s, e] is a block of, or None."""
    block = seq[s - 1:e]
    if "N" in block:
        return None
    period = smallest_period(block)
    if not 0 < period < len(block) or period > len(seq) - len(block):
        return None
    a, b = _periodic_span(seq, s, e, period)
    # the array must offer a placement the block does not already occupy, otherwise `period` is a border of this
    # block and nothing follows from it
    return (a, b, period) if b - a + 1 >= len(block) + period else None


def insert_at(ref: RefSeq, contig: str, pos: int, ins: str, target: int) -> Optional[str]:
    """The same insertion written after reference position `target` instead of after `pos`; None when no rotation
    can express it (the offset is at least as long as the inserted sequence, or it leaves the contig).

    An insertion has no position of its own either: inserting X after p and inserting a ROTATION of X after p + k
    produce the same molecule whenever the k bases traded are the same, exactly as for a deletion, and the rotation
    is why the sequence cannot be compared without the position. grid v4 main_af1.0_d20_s6: of the 23 reads of one
    300 bp insertion, 22 carry it at 961286 and one at 961279; that read's inserted sequence differs from the
    others' by 13 edits where its own errors are 2, so `cluster_sequences` separated it as a second allele, and the
    site was reported twice. Rotated into the frame of the other 22 it is 2 edits away.

    The traded bases are taken from the REFERENCE, as `bcftools norm` takes them: they are bases the read carries
    on the other side of the insertion, where its own alignment matched them to exactly these reference bases, and
    the read's copy of them is not in the inserted sequence. Requiring the read's own first bases to equal them
    instead would refuse the reframe in the case that produces it - the aligner moved the junction because it
    preferred to call those bases inserted rather than write three mismatches (sim2248: the reference has GTATCTG
    where the read's insert starts with GTACTGC)."""
    k = target - pos
    if k == 0:
        return ins
    seq = ref.seq(contig)
    n = len(ins)
    if abs(k) >= n or min(pos, target) < 0 or max(pos, target) > len(seq):
        return None
    if k > 0:       # later: the first k inserted bases become reference, the bases after it join the insert's end
        return ins[k:] + seq[pos:pos + k]
    k = -k          # earlier: the k reference bases before the insertion point become the insert's start
    return seq[target:pos] + ins[:n - k]


def _chance_block(seq_len: int) -> int:
    """The shortest block whose neighbour cannot be an identical copy by chance: 4^-n * seq_len < 1/100."""
    n = 1
    while 4.0 ** -n * max(seq_len, 1) >= 0.01:
        n += 1
    return n


def repeat_block(ref: RefSeq, contig: str, start: int, end: int, before: bool) -> bool:
    """Is the reference block [start, end] (1-based closed) immediately preceded (or followed) by a copy of itself?

    That is the geometry in which the SIZE of a deletion is not a property of every read that carries it. A read
    whose alignment lies inside a tandem array matches the array wherever it is put, so the aligner may slide the
    read's flank by whole copies; minimap2's gap cost grows with the gap, so among those placements it writes the
    SHORTEST gap, and the deletion comes out short by a whole number of copies. Only a read that reaches past the
    array is pinned, and it is the one that writes the long gap: a placement longer than another by exactly such a
    block is the placement of the reads that could not shorten it (grid v4 seed 3, a 1,000 bp deletion whose right
    breakpoint is unique and whose left breakpoint lies in a 300 bp x 12 array: the three reads whose alignment
    begins before the array write 1,000 bp, the four that begin inside it write 400, and not one of the ten reads
    over two cases breaks that rule).

    A block shorter than `_chance_block` is not tested: the neighbouring bases of a micro-homology repeat by chance,
    and a size that differs by one or two bases is the reads' own noise, which the mode already answers."""
    seq = ref.seq(contig)
    n = end - start + 1
    if not (1 <= start <= end <= len(seq)) or n < _chance_block(len(seq)):
        return False
    if "N" in seq[start - 1:end]:
        return False
    return (_common_suffix(seq, start - 1, end) if before else _common_prefix(seq, end, start - 1)) >= n


def canonical_deletion(ref: RefSeq, contig: str, start: int, end: int) -> Canonical:
    """The canonical placement of the deleted interval [start, end] (1-based closed) on `contig`.

    A pure function of the contig's sequence and the interval, memoized on `ref` (a new Canonical each call): the
    clusterer asks it for every signal row, and the reads of one deletion share its interval (stress_circle s1,
    2026-10-08: 575 calls, 10 s of `smallest_period` on the deleted blocks, a 20 kb block costing ~10 ms)."""
    memo = getattr(ref, "_canonical", None)
    if memo is None:
        try:
            memo = ref._canonical = {}
        except AttributeError:
            memo = {}
    key = (contig, start, end)
    hit = memo.get(key)
    if hit is None:
        hit = memo[key] = _canonical_deletion(ref, contig, start, end)
        if len(memo) > 200000:
            memo.clear()
    return replace(hit)


def _canonical_deletion(ref: RefSeq, contig: str, start: int, end: int) -> Canonical:
    seq = ref.seq(contig)
    if not (1 <= start <= end <= len(seq)):
        return Canonical(start, end, 0, None)
    s, e = start, end
    while True:
        k = _common_suffix(seq, s - 1, e)      # slide left while the bases traded are the same known base
        s, e = s - k, e - k
        array = _array_at(seq, s, e)
        if array is None or array[0] >= s:
            break
        e, s = array[0] + (e - s), array[0]    # the array's first base; a slide may still follow
    # `array` is _array_at(seq, s, e) of the placement the loop stopped at (it was computed there and the break
    # changed nothing): the block's period is not computed twice
    return Canonical(s, e, _common_prefix(seq, e, s - 1), array)


_COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}


def canonical_inversion(ref: RefSeq, contig: str, start: int, end: int) -> Canonical:
    """The canonical placement of an inverted interval [start, end] (1-based closed) on `contig` (round 28, 5a; M160).

    Inverting [start, end] and inverting [start - 1, end + 1] write the same haplotype exactly when the base before the
    interval is the complement of the base after it (the inverted copy of each lands where the other was); an
    inversion flanked by an inverted repeat of k bases therefore has k + 1 placements, the junction reads' two
    segments overlap by the repeat on the read, and the aligner puts the junction at the repeat's inner or outer
    edge as it pleases (strain_v1 sau_B1 INV_3 / INV_4: a 3.6 kb inverted repeat, one inversion written twice).
    The canonical placement is the OUTERMOST one (the smallest start, the mirror of a deletion's leftmost
    placement); homlen is the length of the inverted repeat the interval slid over (0 for an inversion in unique
    sequence, which is not moved); it is measured AT the canonical placement, as a deletion's is. The slide never
    crosses an N. Memoized on `ref` like `canonical_deletion`."""
    memo = getattr(ref, "_canonical_inv", None)
    if memo is None:
        try:
            memo = ref._canonical_inv = {}
        except AttributeError:
            memo = {}
    key = (contig, start, end)
    hit = memo.get(key)
    if hit is None:
        seq = ref.seq(contig)
        k = h = 0
        if 1 <= start <= end <= len(seq):
            # outward: [start - k, end + k] writes the same haplotype while the base before the interval is the
            # complement of the base after it (1-based start - 1 - k and end + 1 + k; an N complements nothing)
            while start - 1 - k >= 1 and end + 1 + k <= len(seq) and _COMP.get(seq[start - 2 - k]) == seq[end + k]:
                k += 1
            s, e = start - k, end + k
            # HOMLEN at the reported placement, the deletion convention: how far the interval could slide back INWARD
            # from its outermost placement = the inverted repeat it holds at its two ends (an interval written at the
            # outer edges of the repeat already carries the whole repeat; one written inside it slid over it)
            while s + h < e - h and _COMP.get(seq[s - 1 + h]) == seq[e - 1 - h]:
                h += 1
        hit = memo[key] = Canonical(start - k, end + k, h, None)
        if len(memo) > 200000:
            memo.clear()
    return replace(hit)
