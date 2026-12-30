"""Sequences that carry the mask of their confident bases, and read-against-read statistics over the both-confident columns.

Why (ladder/reports/ont_pool_confidence_plan_2026-12-12.md): on Oxford Nanopore R10.4.1 reads the error sits in the
low-quality bases. Over the columns where BOTH reads have Phred >= `platform.active().confident_q` two reads of the same
strain agree at >= 0.99 in 96 % of the pairs (65 % with the credit rule). The extend stage compares reads with walks built
from reads, so the mask of confident bases must travel with the sequence. This module is step 1: the carrier class and
the pair statistics; the read-against-read bars of extend.py and bridge.py call them through `stat_hit` / `stat_edlib`
(`PairStat`, steps 4 to 6).

`ConfSeq(str)` is a str (same value, hash and equality, so mappy, edlib, dict keys and every str consumer take it
unchanged; tested in tests/test_ont_confseq.py) with a boolean mask of the same length, True = confident base. The mask
is stored packed (1 bit per base); an all-confident ConfSeq stores nothing. `.mask` unpacks lazily into a read-only
numpy bool array that is cached on the instance (`drop_cache()` releases it, the packed bits stay).

The mask is KEPT through: slicing (``s[a:b]``, ``s[::-1]``; an int index gives a plain 1-char str), ``+`` with a ConfSeq
or with a plain str on either side (a plain operand is all confident), `translate` (so `finddel.extend.revcomp`, which is
``s.translate(RC)[::-1]``, keeps and reverses the mask unchanged), `upper`, `rc()`, pickling, `copy`. The mask is LOST
(the result is a plain str, so all confident) through every other str operation: ``"".join(...)``, `replace`, `strip`,
`format`, f-strings, ``%``, `lower` (deliberately: lower case is the pool's own marker of unconfident bases, see
`ConfSeq.from_lowercase`), `str(s)`. `plain(s)` makes the plain copy on purpose. Code that builds a sequence from
ConfSeq parts must use ``+`` and slices, never `join`.

mappy and edlib accept a ConfSeq exactly like a str (both read the str buffer; checked by the tests), so no `plain()`
is needed at their call boundaries.

Statistics. Over a pairwise alignment (a CIGAR in the orientation of the hit; mappy's, or edlib's extended CIGAR):
  - a mismatch at a column where both bases are confident = 1 error and 1 column; a match there = 1 column;
  - an indel event shorter than `big` (50): 1 error and 1 column when its own bases and the flanking bases of BOTH
    sequences (one before, one after the event, wherever they exist) are confident, otherwise nothing;
  - an indel of `big` or more is left out of both counts;
  - `aligned` = the M / = / X columns, confident or not.
These are the rules of `finddel.signals.confident_identity` (record level) and of `compare` in
bench/ont_isolates/read_pair_identity.py (the measurement), which the tests reproduce column by column.
`bar_identity` turns the triple into an identity, or None when the both-confident columns are too few.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np

from . import platform

# Floors of `bar_identity` (plan section 4 "Too few both-confident columns"), calibrated 2026-12-12 on the 8,100 isolate
# read pairs (logs/ont_hq_identity/read_pairs.tsv.gz, 5 kb windows, Q20) and on independent windows of 50 to 5,000 bases of
# the reads of one isolate case (ladder/reports/ont_pair_bars_impl_2026-12-12.md):
#  - the both-confident fraction of a pair has median 0.885, quartiles 0.80 / 0.92; 4.5 % of the pairs lie below 0.3 and
#    there the identity over those columns separates one strain from another no better than the half credit did (AUC
#    0.63 against 0.63; 0.76 at 0.4-0.5, 0.80 at 0.5-0.6, 0.85 above 0.6): a pair of which a read has Q >= 20 on fewer
#    than about a third of its bases carries essentially no confident evidence.
#  - the absolute floor is 20 columns: a 50 base comparison (the smallest `_tail_matches`) then needs 40 % of its bases
#    in both-confident columns, and a comparison of 100 bases or more is bound by the fraction alone below 67 columns.
MIN_BOTH_COLS = 20    # absolute floor on both-confident columns (capped by the number of aligned columns)
MIN_BOTH_FRAC = 0.3   # both-confident columns must be at least this fraction of the aligned columns
EPS = 1e-9            # slack of the identity >= cut test (1 - 1/50 is 0.98 up to rounding)

unmasked = 0          # plain str operands met by the pair functions while the platform has a confident_q (see expect_mask)


def reset_counters() -> None:
    global unmasked
    unmasked = 0


def expect_mask(*seqs) -> None:
    """Count the operands that are plain str although the platform works with masks (`confident_q` > 0): a pool read
    that lost its mask on the way, a foreign FASTA read without qualities. A reference flank or an anchor is plain by
    nature; the counter is a diagnostic of how often the fallback "all confident" is taken, not an error."""
    global unmasked
    if platform.active().confident_q:
        unmasked += sum(1 for s in seqs if not isinstance(s, ConfSeq))


_RC = str.maketrans("ACGTacgt", "TGCAtgca")   # the table of finddel.extend.RC
_ONES = np.ones(1 << 16, dtype=bool)
_ONES.flags.writeable = False


def _ones(n: int) -> np.ndarray:
    global _ONES
    if n > len(_ONES):
        _ONES = np.ones(max(n, 2 * len(_ONES)), dtype=bool)
        _ONES.flags.writeable = False
    return _ONES[:n]


def _unpack(packed: bytes, n: int) -> np.ndarray:
    a = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=n).astype(bool)
    a.flags.writeable = False
    return a


class ConfSeq(str):
    """A str with a mask of confident bases (see the module docstring)."""

    __slots__ = ("_packed", "_arr")

    def __new__(cls, seq: str = "", mask=None):
        """``mask``: None (all confident), a numpy bool array of len(seq) (True = confident), or ``bytes`` of the bits
        packed by ``np.packbits`` (bit order big, the layout of `.packed`)."""
        self = str.__new__(cls, seq)
        n = len(self)
        self._packed = None
        self._arr = None
        if mask is None:
            return self
        if isinstance(mask, (bytes, bytearray)):
            if len(mask) != (n + 7) // 8:
                raise ValueError(f"packed mask of {len(mask)} bytes for {n} bases")
            arr = _unpack(bytes(mask), n)
        else:
            arr = np.asarray(mask, dtype=bool)
            if arr.shape != (n,):
                raise ValueError(f"mask of shape {arr.shape} for {n} bases")
        self._set(arr)
        return self

    def _set(self, arr: np.ndarray) -> None:
        """Store ``arr`` (bool, len = len(self)) packed; nothing when all confident."""
        if arr.all():
            self._packed = None
            self._arr = None
            return
        self._packed = np.packbits(arr).tobytes()
        if arr.flags.writeable or not arr.flags.c_contiguous or arr.base is not None:
            arr = np.array(arr, dtype=bool)
            arr.flags.writeable = False
        self._arr = arr

    @classmethod
    def from_lowercase(cls, raw: str) -> "ConfSeq":
        """A string whose lower-case letters mark the unconfident bases; the stored string is upper-case."""
        b = np.frombuffer(str.encode(raw, "latin-1"), dtype=np.uint8)
        low = (b >= 97) & (b <= 122)
        return cls(raw.upper(), None if not low.any() else ~low)

    @classmethod
    def from_quals(cls, seq: str, quals, q: int) -> "ConfSeq":
        """Confident = Phred >= ``q``. ``quals``: a sequence / array of per-base Phred values, or None (all confident)."""
        if quals is None:
            return cls(seq)
        return cls(seq, np.asarray(quals) >= q)

    # ---- the mask
    @property
    def mask(self) -> np.ndarray:
        """The mask as a read-only numpy bool array (all True when there is none)."""
        if self._packed is None:
            return _ones(len(self))
        if self._arr is None:
            self._arr = _unpack(self._packed, len(self))
        return self._arr

    @property
    def packed(self) -> Optional[bytes]:
        """The packed mask bits (None when all confident)."""
        return self._packed

    def has_unconfident(self) -> bool:
        return self._packed is not None

    def drop_cache(self) -> None:
        """Release the unpacked array (1 byte per base); the packed bits stay."""
        self._arr = None

    def copy(self) -> "ConfSeq":
        out = str.__new__(ConfSeq, str(self))
        out._packed = self._packed
        out._arr = self._arr
        return out

    __copy__ = copy

    def __deepcopy__(self, memo):
        return self.copy()

    def __reduce__(self):
        return (_rebuild, (str(self), self._packed))

    # ---- operations that keep the mask
    def _like(self, text: str, arr: Optional[np.ndarray]) -> "ConfSeq":
        out = str.__new__(ConfSeq, text)
        out._packed = None
        out._arr = None
        if arr is not None:
            out._set(arr)
        return out

    def __getitem__(self, key):
        if not isinstance(key, slice):
            return str.__getitem__(self, key)      # int index: a plain 1-char str
        text = str.__getitem__(self, key)
        if self._packed is None:
            return self._like(text, None)
        return self._like(text, self.mask[key])

    def __add__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        text = str.__add__(self, other)
        om = other.has_unconfident() if isinstance(other, ConfSeq) else False
        if self._packed is None and not om:
            return self._like(text, None)
        return self._like(text, np.concatenate((self.mask, mask_of(other))))

    def __radd__(self, other):
        if not isinstance(other, str):
            return NotImplemented
        text = str.__add__(other, self)
        if self._packed is None:
            return self._like(text, None)
        return self._like(text, np.concatenate((mask_of(other), self.mask)))

    def translate(self, table):
        text = str.translate(self, table)
        if len(text) != len(self):
            return text                              # not length preserving: the mask has no meaning
        return self._like(text, self.mask if self._packed is not None else None)

    def upper(self):
        text = str.upper(self)
        if len(text) != len(self):
            return text
        return self._like(text, self.mask if self._packed is not None else None)

    def lower(self):
        """A plain str (deliberately): lower case is the pool's own marker of unconfident bases."""
        return str.lower(self)

    def rc(self) -> "ConfSeq":
        """The reverse complement, the mask reversed (the same as `finddel.extend.revcomp`)."""
        return self.translate(_RC)[::-1]


def _rebuild(text: str, packed: Optional[bytes]) -> ConfSeq:
    return ConfSeq(text, packed)


def plain(s: str) -> str:
    """A plain str copy (drops the mask on purpose)."""
    return s if type(s) is str else str(s)


def mask_of(s: str) -> np.ndarray:
    """The confident-base mask of any str: the ConfSeq's, or all True for a plain str. Read-only; do not write."""
    if isinstance(s, ConfSeq):
        return s.mask
    return _ones(len(s))


def is_masked(s: str) -> bool:
    """True when ``s`` is a ConfSeq that carries at least one unconfident base."""
    return isinstance(s, ConfSeq) and s._packed is not None


def mask_ok(s: str) -> bool:
    """The invariant of a sequence that may carry a mask: the mask is as long as the sequence (tests; not called on the
    production paths)."""
    return len(mask_of(s)) == len(s)


def unreadable_end(s: str, side: str = "R") -> int:
    """The number of bases of the unreadable end of ``s``: ``side`` "R" = the suffix (a sequence whose tip is its
    right end: a read tail running outward to the right, a walk's R end), "L" = the prefix (a tail running to the left,
    a walk's L end in reference orientation). 0 for a plain str (all confident) and for an end that is readable.

    Mechanism (mins f_40k_45k, Nanopore R10.4.1, 2026-12-13): a statistic over the both-confident columns is decidable
    only with `MIN_BOTH_COLS` such columns that are at least `MIN_BOTH_FRAC` of the aligned columns, so a stretch
    of a sequence that is almost all unconfident can never be compared with anything: no read can "continue" a walk
    whose tip it is. Real R10.4.1 reads end like this (20,000 real reads: 11.6 % of the tails have a terminal stretch
    of >= 200 bases after the last run of 50 confident bases), and a walk's tip is a read's end: the 589 and the 746
    bases that stopped the 40 kb allele's R walks (`no_growth`) were one read's end each.

    The end is the sequence after the LAST DECIDABLE WINDOW, a run of `MIN_BOTH_COLS` consecutive confident bases (a
    comparison confined to it has `MIN_BOTH_COLS` both-confident columns, fraction 1), and it is unreadable when its
    own confident fraction is below `MIN_BOTH_FRAC` (the decidability floor: a comparison against it can never reach the
    floor) and it is at least `MIN_BOTH_COLS` long (a shorter stretch decides nothing either way). A sequence without
    a decidable window is unreadable as a whole when its confident fraction is below the floor.

    Not "the longest terminal stretch whose confident fraction is below the floor": a long junk end pulls good
    sequence into that stretch (real reads: it cuts beyond the stretch after the last 50-run in 9 % of the tails and
    20 % of the heads, up to whole reads that end in 50 confident bases; the mins walk's 589-base stretch came out 782
    bases). Measured in ladder/reports/ont_unreadable_ends_impl_2026-12-13.md."""
    n = len(s)
    if n < MIN_BOTH_COLS or not is_masked(s):
        return 0
    m = np.asarray(s.mask if side == "R" else s.mask[::-1], dtype=np.int64)
    cs = np.concatenate(([0], np.cumsum(m)))
    runs = np.nonzero(cs[MIN_BOTH_COLS:] - cs[:-MIN_BOTH_COLS] == MIN_BOTH_COLS)[0]
    e = int(runs[-1]) + MIN_BOTH_COLS if len(runs) else 0     # the end of the last decidable window
    tail = n - e
    if tail < MIN_BOTH_COLS or (cs[n] - cs[e]) >= MIN_BOTH_FRAC * tail:
        return 0
    return tail


def drop_unreadable_end(s: str, side: str = "R") -> str:
    """``s`` without its unreadable end (`unreadable_end`); the mask of what stays is kept."""
    k = unreadable_end(s, side)
    if not k:
        return s
    return s[:len(s) - k] if side == "R" else s[k:]


def encode_unconfident(mask) -> str:
    """The unconfident bases of ``mask`` (bool array, True = confident) as 0-based half-open intervals
    "start-end,start-end" (the `clip_conf` column of signals.tsv); "" when every base is confident."""
    m = np.asarray(mask, dtype=bool)
    if m.all():
        return ""
    d = np.diff(np.concatenate(([0], (~m).astype(np.int8), [0])))
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return ",".join(f"{a}-{b}" for a, b in zip(st.tolist(), en.tolist()))


def decode_unconfident(text, n: int) -> np.ndarray:
    """The inverse of `encode_unconfident`: a bool mask of length ``n`` (a missing / empty text = all confident)."""
    m = np.ones(n, dtype=bool)
    if isinstance(text, str) and text:
        for iv in text.split(","):
            a, b = iv.split("-")
            m[int(a):int(b)] = False
    return m


def conf_word(seq) -> str:
    """The comment word (with its leading space) that carries ``seq``'s mask through a FASTA record: ` conf=<intervals>`
    (`encode_unconfident`), ` conf=none` for a ConfSeq whose bases are all confident; "" for a plain str and on a
    platform without confident bases (hifi writes what it always wrote).

    Mechanism (Nanopore R10.4.1, 2026-12-13): the PARTIAL tail big-events writes as the seed of a walk is a ConfSeq
    whose mask `mask_from_reads` built from the reads that made the consensus (`molecules._allele`), and the FASTA
    line is plain text: `finddel extend` rebuilt the mask from the row's own clip tails, which a consensus longer than
    every clip tail (its far part comes from the reads' longer windows) does not reach, so bases that confident reads
    wrote came back unconfident (eco af1 AF3_1_C:4296677 R, a 16,261-base seed). The mask travels with the record."""
    if not active() or not isinstance(seq, ConfSeq):
        return ""
    return " conf=" + (encode_unconfident(seq.mask) or "none")


def with_conf_word(seq: str, word) -> str:
    """``seq`` (a FASTA record's sequence) as the ConfSeq its `conf=` comment ``word`` names (None / "" = the record
    carries none: the plain str comes back, and the reader rebuilds a mask as it did before the word existed)."""
    if not word or not active():
        return seq
    if word == "none":
        return ConfSeq(seq)
    # the word and the sequence are written together; intervals beyond the sequence mean the record was changed after
    # it was written (a trimmed or replaced sequence line), and a mask laid over other bases is a wrong mask, not a
    # shorter one (`decode_unconfident` would clip it silently)
    last = max(int(iv.split("-")[1]) for iv in word.split(","))
    if last > len(seq):
        raise ValueError(f"conf= names bases up to {last} of a sequence of {len(seq)}: the FASTA record was changed "
                         f"after it was written; write the stage's output again")
    return ConfSeq(seq, decode_unconfident(word, len(seq)))


def conf_clip(seq, text) -> str:
    """``seq`` (a signals.tsv `clip_seq`) as a ConfSeq with the mask of its `clip_conf` ``text`` (NaN / None / "" = all
    confident, a plain str comes back as a ConfSeq without mask)."""
    if not isinstance(text, str) or not text:
        return ConfSeq(seq)
    return ConfSeq(seq, decode_unconfident(text, len(seq)))


SHORT_SEQ = 200       # below this a sequence is placed in a read by edlib: the map presets seed nothing so short


def _held_at(text: str, up: str, want: Optional[int], limit: int = 64) -> Optional[int]:
    """Where ``text`` holds ``up`` exactly: the only occurrence, or with an anchor (``want`` = the offset the anchor
    predicts) the occurrence nearest to it; None when it is not held, or held more than once with no anchor to choose."""
    occ = []
    at = text.find(up)
    while at >= 0 and len(occ) < limit:
        occ.append(at)
        at = text.find(up, at + 1)
    if not occ or (len(occ) > 1 and want is None):
        return None
    return occ[0] if want is None else min(occ, key=lambda x: abs(x - want))


def mask_from_reads(seq: str, reads, preset: Optional[str] = None, anchors=None) -> str:
    """``seq`` as a ConfSeq whose mask is rebuilt from the reads that wrote it: a base is confident where at least one
    of ``reads`` (ConfSeq, same strand) carries the same base, confidently, at that column of its placement on ``seq``
    (one placement per read, as `_vote` places one vote per read). The mask ``seq`` may carry itself is not read.

    Mechanism (Nanopore R10.4.1, 2026-12-13): a sequence that crossed a stage boundary as plain text lost its mask, and
    a plain str is all confident. That holds for a reference and for a deep consensus; the PARTIAL tail big-events
    writes as the seed of a walk is the "consensus" of the haplotype's reads, very often ONE or two reads, so the
    first kilobases of every walk were raw read bases counted as confident, and a both-confident comparison through a
    seed counted every error of the seed's read (kpn AF8_1_C:2291118: the 4,616-base seed of one read against the
    walk that landed, 0.9896 over "4,232 both-confident" columns, in truth a one-sided statistic).

    The placement of a read, in this order: (1) the read holds the sequence itself (the consensus of a one-read allele
    is a slice of that read, a one-read seed is its tail): its mask there, no alignment (aligning such a sequence to
    its own read inside a tandem array was 1.0 s in mappy for 3.5 kb); (2) a sequence under `SHORT_SEQ` bases: its best
    edlib placement in the read (the map presets seed nothing so short: a 60-base seed found no hit in 48 of 60
    trials); (3) the read's best + strand mappy hit. ``anchors`` (one per read, or None): (read offset, sequence
    offset) of a point the two share by construction (a window's junction and its consensus's, the breakpoint end of a
    tail and of its seed). Where a read can be placed at several copies (a tandem array) the anchor chooses the copy;
    without one an ambiguous exact or edlib placement is left to (3) and (3) takes the longest hit.

    A base no placed read confirms confidently is unconfident. When NO read can be placed (or there is none) nothing
    is known about the sequence and it comes back unchanged, all confident as before: an all-unconfident sequence
    would fail every bar it meets, silently."""
    reads = list(reads)
    anchors = list(anchors) if anchors is not None else [None] * len(reads)
    pairs = [(t, a) for t, a in zip(reads, anchors) if t]
    if not seq or not pairs:
        return seq
    import edlib
    import mappy
    up = str(seq).upper()
    n = len(up)
    s_arr = np.frombuffer(up.encode("latin-1"), dtype=np.uint8)
    out = np.zeros(n, dtype=bool)
    placed = 0
    al = None
    for t, anc in pairs:
        text = str(t).upper()
        t_mask = mask_of(t)
        want = None if anc is None else int(anc[0]) - int(anc[1])      # the read offset of seq[0], were there no indel
        at = _held_at(text, up, want)
        if at is not None:                                               # (1)
            out |= t_mask[at:at + n]
            placed += 1
            continue
        if n < SHORT_SEQ:                                                # (2)
            r = edlib.align(up, text, mode="HW", task="locations", k=edit_cap(n))
            locs = r["locations"] if r["editDistance"] >= 0 else []
            if locs and (len(locs) == 1 or want is not None):
                st, en = locs[0] if want is None else min(locs, key=lambda x: abs(x[0] - want))
                q, i = st, 0
                path = edlib.align(up, text[st:en + 1], mode="NW", task="path")["cigar"] or ""
                for m in _EDLIB_TOKEN.finditer(path):
                    k, op = int(m.group(1)), m.group(2)
                    if op == "=":
                        out[i:i + k] |= t_mask[q:q + k]
                    if op in "=XI":                                      # I: a base of the sequence the read lacks
                        i += k
                    if op in "=XD":
                        q += k
                placed += 1
                continue
        if al is None:
            al = mappy.Aligner(seq=up, preset=preset or platform.active().map_preset)
        best = None                                                      # (3)
        for h in al.map(text):
            if h.strand != 1:
                continue
            key = (h.mlen,) if want is None else (-min(abs(h.q_st - h.r_st - want), abs(h.q_en - h.r_en - want)), h.mlen)
            if best is None or key > best[0]:
                best = (key, h)
        if best is None:
            continue
        h = best[1]
        t_arr = np.frombuffer(text.encode("latin-1"), dtype=np.uint8)
        q, r = h.q_st, h.r_st
        for k, op in h.cigar:
            if op in (0, 7, 8):
                out[r:r + k] |= (s_arr[r:r + k] == t_arr[q:q + k]) & t_mask[q:q + k]
                q += k
                r += k
            elif op == 1:
                q += k
            elif op in (2, 3):
                r += k
        placed += 1
    if not placed:
        return seq
    return ConfSeq(up, out)


def revcomp_any(s: str) -> str:
    """The reverse complement of a str, the mask reversed when it is a ConfSeq (same as `finddel.extend.revcomp`)."""
    return s.translate(_RC)[::-1]


# ---------------------------------------------------------------- pair statistics
_QCONS = np.array([1, 1, 0, 0, 1, 0, 0, 1, 1], dtype=np.int64)   # CIGAR ops M I D N S H P = X: consumes query
_TCONS = np.array([1, 0, 1, 1, 0, 0, 0, 1, 1], dtype=np.int64)   # consumes target
_ALIGNED = np.array([1, 0, 0, 0, 0, 0, 0, 1, 1], dtype=bool)
_EDLIB_OPS = {"M": 0, "I": 1, "D": 2, "=": 7, "X": 8}
_EDLIB_TOKEN = re.compile(r"(\d+)([MID=X])")


def _bytes_upper(s: str) -> np.ndarray:
    b = np.frombuffer(str.encode(s, "latin-1"), dtype=np.uint8)
    return np.where((b >= 97) & (b <= 122), b - 32, b)


def _point_ok(mp: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Confident at index ``idx`` (a position outside the sequence is no flank: counts as confident). ``mp`` = the mask
    padded with True on both sides."""
    return mp[np.clip(idx + 1, 0, len(mp) - 1)]


def _range_ok(cs: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """All bases of [lo, hi) confident; ``cs`` = 0 + cumulative sum of the mask."""
    n = len(cs) - 1
    lo = np.clip(lo, 0, n)
    hi = np.clip(hi, 0, n)
    return (cs[hi] - cs[lo]) == (hi - lo)


def pair_from_cigar(cigar, q: str, t: str, q_st: int = 0, t_st: int = 0, big: int = 50, keep_big: bool = False):
    """(errors, columns, aligned_columns) of the alignment ``cigar`` (a list of (length, op), op 0 = M, 1 = I (bases only
    in the query), 2 = D (bases only in the target), 7 / 8 = / X) of ``q`` against ``t``, both strings in the
    orientation of the alignment, which starts at 0-based ``q_st`` / ``t_st``. Module docstring: the rules.
    ``keep_big``: an indel of ``big`` or more bases counts its bases as errors AND as columns (confident or not), as the
    identity mlen / blen and edlib's distance do; the default leaves it out of both counts."""
    if len(cigar) == 0:
        return 0, 0, 0
    ca = np.asarray(cigar, dtype=np.int64).reshape(-1, 2)
    n, op = ca[:, 0], ca[:, 1]
    ql = n * _QCONS[op]
    tl = n * _TCONS[op]
    qs = q_st + np.cumsum(ql) - ql           # query / target offset at the start of each operation
    ts = t_st + np.cumsum(tl) - tl
    mq = q.mask if isinstance(q, ConfSeq) and q._packed is not None else None
    mt = t.mask if isinstance(t, ConfSeq) and t._packed is not None else None
    errors = columns = 0
    # --- aligned columns
    aln = _ALIGNED[op]
    na = n[aln]
    aligned = int(na.sum())
    if aligned:
        first = np.cumsum(na) - na
        within = np.arange(aligned) - np.repeat(first, na)
        qi = np.repeat(qs[aln], na) + within
        ti = np.repeat(ts[aln], na) + within
        qb = _bytes_upper(q)
        tb = _bytes_upper(t)
        mism = qb[qi] != tb[ti]
        if mq is None and mt is None:
            columns = aligned
            errors = int(mism.sum())
        else:
            both = np.ones(aligned, dtype=bool)
            if mq is not None:
                both &= mq[qi]
            if mt is not None:
                both &= mt[ti]
            columns = int(both.sum())
            errors = int((mism & both).sum())
    # --- small indel events
    ev = ((op == 1) | (op == 2)) & (n < big)
    if ev.any():
        e_op, e_n, e_q, e_t = op[ev], n[ev], qs[ev], ts[ev]
        ok = np.ones(len(e_op), dtype=bool)
        ins = e_op == 1
        if mq is not None:
            mpq = np.concatenate(([True], mq, [True]))
            csq = np.concatenate(([0], np.cumsum(mq)))
            ok &= _point_ok(mpq, e_q - 1)
            ok &= _point_ok(mpq, np.where(ins, e_q + e_n, e_q))
            ok &= ~ins | _range_ok(csq, e_q, e_q + e_n)
        if mt is not None:
            mpt = np.concatenate(([True], mt, [True]))
            cst = np.concatenate(([0], np.cumsum(mt)))
            ok &= _point_ok(mpt, e_t - 1)
            ok &= _point_ok(mpt, np.where(ins, e_t, e_t + e_n))
            ok &= ins | _range_ok(cst, e_t, e_t + e_n)
        k = int(ok.sum())
        errors += k
        columns += k
    if keep_big:
        bg = ((op == 1) | (op == 2)) & (n >= big)
        if bg.any():
            nb = int(n[bg].sum())
            errors += nb
            columns += nb
    return errors, columns, aligned


def indel_confident_size(q: str, t: str, q_off: int, t_off: int, n: int, op: int) -> int:
    """How many CONFIDENT bases does ONE indel event of an alignment of ``q`` against ``t`` read, whatever its length;
    0 when the gap is not read. A gap is read where the gap point is confident in the sequence that LACKS the bases (its
    base before and its base after the point; a position outside the sequence is no flank) and the flanking bases of the
    other sequence around its extra bases are confident (the flank rule of the small indels of `pair_from_cigar`). Its
    size as read = the confident bases among its own bases (op 1: the inserted bases of ``q``; op 2: the deleted bases of
    ``t``); an error burst (a gap point inside Phred < confident_q bases, or an insertion of mostly unconfident bases)
    reads as 0 or as a small size. ``q_off`` / ``t_off`` = the 0-based offsets of the event's first base. A plain str is
    all confident (the size is ``n``)."""
    def ok(s, i):
        return i < 0 or i >= len(s) or not isinstance(s, ConfSeq) or s._packed is None or bool(s.mask[i])
    if op == 1:     # bases only in q: t lacks them
        lack, extra, l_off, e_off = t, q, t_off, q_off
    else:           # bases only in t: q lacks them
        lack, extra, l_off, e_off = q, t, q_off, t_off
    if not (ok(lack, l_off - 1) and ok(lack, l_off) and ok(extra, e_off - 1) and ok(extra, e_off + n)):
        return 0
    if not isinstance(extra, ConfSeq) or extra._packed is None:
        return n
    return int(extra.mask[max(0, e_off):min(len(extra), e_off + n)].sum())


def pair_from_hit(h, s: str, t: str, big: int = 50, keep_big: bool = False):
    """`pair_from_cigar` for a mappy hit ``h`` of read ``s`` against target ``t`` (the strand -1 query is reverse
    complemented here, as the code base does)."""
    expect_mask(s, t)
    if h.strand == 1:
        return pair_from_cigar(h.cigar, s, t, h.q_st, h.r_st, big, keep_big)
    return pair_from_cigar(h.cigar, revcomp_any(s), t, len(s) - h.q_en, h.r_st, big, keep_big)


def pair_from_edlib(a: str, b: str, mode: str = "NW", k: int = -1, big: int = 50, keep_big: bool = False):
    """Align ``a`` (query) against ``b`` (target) with edlib (task path) and return (errors, columns, aligned), or None
    when edlib finds no alignment within ``k``. edlib's extended CIGAR (= X I D; I = bases only in ``a``) is parsed;
    in HW / SHW mode the alignment starts at the first location in ``b``."""
    import edlib
    expect_mask(a, b)
    r = edlib.align(a, b, mode=mode, task="path", k=k)
    if r["editDistance"] < 0 or r.get("cigar") is None:
        return None
    cig = [(int(m.group(1)), _EDLIB_OPS[m.group(2)]) for m in _EDLIB_TOKEN.finditer(r["cigar"])]
    t_st = r["locations"][0][0] if mode == "HW" else 0
    return pair_from_cigar(cig, a, b, 0, t_st, big, keep_big)


def bar_identity(errors: int, columns: int, aligned: int, min_cols: int = MIN_BOTH_COLS,
                 min_frac: float = MIN_BOTH_FRAC) -> Optional[float]:
    """1 - errors / columns over the both-confident columns, or None when they are too few: fewer than
    max(min_frac * aligned, min(min_cols, aligned)). The first term makes the floor relative (a 60-base comparison needs
    30 columns, not 100), the second keeps a tiny comparison from passing on a handful of columns. The module constants
    are calibrated (see their comment)."""
    if columns <= 0 or aligned <= 0:
        return None
    if columns < max(min_frac * aligned, min(min_cols, aligned)):
        return None
    return 1.0 - errors / columns


# ---------------------------------------------------------------- the helper every read-against-read bar calls
def active() -> bool:
    """Do the read-against-read bars compare the identity over the both-confident columns? True on a platform with
    `confident_q` > 0 (ont); False on hifi."""
    return platform.active().confident_q > 0


class PairStat(tuple):
    """(identity, errors, columns, aligned) of one comparison over its both-confident columns; ``identity`` is None when
    they are too few (`bar_identity`): the bar fails, as a record with no confident base fails in
    `signals.evidence_identity`. ``errors`` / ``columns`` / ``aligned`` are the counts of `pair_from_cigar`."""
    __slots__ = ()
    identity = property(lambda s: s[0])
    errors = property(lambda s: s[1])
    columns = property(lambda s: s[2])
    aligned = property(lambda s: s[3])

    def __new__(cls, identity, errors=0, columns=0, aligned=0):
        return tuple.__new__(cls, (identity, errors, columns, aligned))

    def passes(self, min_identity: float) -> bool:
        """The bar: identity over the both-confident columns >= the bar's own cut (unchanged from hifi)."""
        return self[0] is not None and self[0] + EPS >= min_identity

    def value(self) -> float:
        """The identity, 0.0 when undecidable (where a number is needed, such as the median of E2)."""
        return 0.0 if self[0] is None else self[0]

    def text(self) -> str:
        """For a refusal / log message: the identity and the number of both-confident columns it rests on."""
        if self[0] is None:
            return f"too few both-confident columns ({self[2]} of {self[3]})"
        return f"{self[0]:.4f} over {self[2]} both-confident of {self[3]} columns"


NO_ALIGNMENT = PairStat(None, 0, 0, 0)


def stat_of(triple) -> PairStat:
    """The `PairStat` of (errors, columns, aligned) (None = no alignment)."""
    if triple is None:
        return NO_ALIGNMENT
    e, c, a = triple
    return PairStat(bar_identity(e, c, a), e, c, a)


def stat_hit(h, s: str, t: str, big: int = 50, keep_big: bool = False) -> PairStat:
    """The statistic of a mappy hit ``h`` of read / walk ``s`` against target ``t`` (see `pair_from_hit`). ``keep_big``:
    the bar today counts the bases of a >= ``big`` indel (the identity mlen / blen: True); a bar that removes them
    (`collapsed_array`, `_vote`) takes False."""
    return stat_of(pair_from_hit(h, s, t, big, keep_big))


def stat_edlib(a: str, b: str, mode: str = "NW", k: int = -1, big: int = 50, keep_big: bool = True) -> PairStat:
    """The statistic of the edlib alignment (task path) of ``a`` against ``b``; NO_ALIGNMENT when the edit distance
    exceeds ``k`` (a speed bound: the callers pass the edit distance beyond which a pair is no longer the same molecule
    whatever its mask, see `edit_cap`). edlib counts every indel base, so ``keep_big`` is True by default."""
    return stat_of(pair_from_edlib(a, b, mode, k, big, keep_big))


# an observed identity below 0.7 over a comparison is no read pair of one strain (q05 of the 5,400 same-strain isolate
# read pairs is 0.878): beyond this edit distance edlib stops, which bounds the time of a hopeless pair, never the verdict
EDIT_CAP_FRAC = 0.3


def edit_cap(n: int) -> int:
    """The ``k`` of `stat_edlib` for a comparison over ``n`` bases."""
    return int(EDIT_CAP_FRAC * n) + 1
