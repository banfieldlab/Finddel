"""Tandem repeats at InDel breakpoints: Tandem Repeats Finder (TRF, Benson 1999), read by the default pipeline.

shuai, 2026-09-30: "对于tandem repeat，我倾向于用成熟的第三方工具" - the detector is TRF 4.09, run once per
contig with the parameters its documentation recommends (match 2, mismatch 7, indel 7, PM 80, PI 10, minscore 50)
and MaxPeriod 2000, TRF's own ceiling (a larger value is silently accepted and reports NOTHING, measured). It
replaced a pure-Python detector (k-mer previous-occurrence votes + a banded unit walk, 2026-09-30 a7eecc5 ..
8e149a3): on the 252 truth arrays of the tandem unit sweep both find every array, but on 2 % diverged arrays
TRF's bounds are within 0-4 bp (median 0, q90 2-4) where the band walk was 14-28 bp off (q90 94-151).

What this module adds to TRF's raw table is only the choice between OVERLAPPING entries, which TRF reports on
purpose (every period it can align: an array, its harmonics, the larger structure it is a block of):

  1. Harmonics dropped: of two entries whose periods are near multiples (one lying >= 0.8 inside the other),
     the smaller period stays unless the larger aligns its copies significantly better (TRF's 1,000 for 500 and
     423 for 141 go; 397_C's 32 bp sub-motif at 0.75 inside a 96 bp array at 0.96 goes, the 96 stays).
  2. Same period, overlapping: one array written in fragments or twice; the highest TRF score stays.
  3. An array is an entry of >= min_copies copies (TRF's copy number). The unit is TRF's consensus size.
  4. Higher-order repeat (HOR): an entry whose period is >= 2x an array's unit and not a near multiple of it,
     that holds >= 0.8 of the array and reaches past it by at least one unit, is that array's HOR (susan 1331_C:
     141 bp arrays inside a 1,587 bp period). A HOR needs no min_copies (2 copies with an array inside are a
     repeat structure); a 2-copy entry with no array inside is a plain duplication and is not reported.
  5. For TR_CLASS only (`tandem_classes`, not the annotation): a plain duplication of the reference segment ADJACENT
     to the breakpoint, or its reversal, IS a copy-number change (reference 1 copy -> ALT 2, or 2 -> 1), although no
     haplotype holds an array of >= 3 copies for rule 3. The missing candidate is built from the event's own
     sequence (`_adjacent_copy_candidates`): S is k whole copies of the reference bases right before or right after
     it, by the same two tests the TRF units pass (error budget + shuffle). Found on susan CPR 1492_C (2026-10-02):
     ONE 630 bp copy in the reference, 1-6 copies in the reads; 1 -> 3 was copy_number, 1 -> 2 and 2 -> 1 were None.
     Stated limit: an array lying INSIDE a compound insert, away from its breakpoints (1492_C REP_2: a 7.2 kb insert
     carrying 630 bp x 6.4 at 543 bp from its start), is not a candidate (`_near` tests the breakpoints only).

Identity = TRF's percent matches between adjacent copies / 100 (1.0 = exact copies). No identity floor of our
own: TRF's minscore decides what a repeat is. Limits, TRF's, stated and not worked around (measured 2026-09-30):
  - units above 2,000 bp are not seen (susan circular: 3 of 651 arrays, e.g. 70_C 4,341 bp x 4, which TRF
    reports as sub-2 kb fragments of < 3 copies, so nothing is written there);
  - a VNTR whose copy spacing varies is reported over its regular stretch only (3301_C: copies of one 1.2 kb
    unit at 163,564 ... 170,764, spacing 924-1,434 bp; TRF 164,489-169,094, 3.8 copies);
  - a 2-copy higher-order repeat is reported only when TRF aligns it (1331_C's 1,587 bp: yes; a synthetic
    [141 bp x 6][600 bp] x 2 block: 3 of 12 draws; x 3: yes);
  - an array scoring below minscore 50 (~ 25 bp of repeated sequence, e.g. a 12 bp x 3 exact STR) is not seen.

Consumers: `refine.annotate_tandem` (column tandem_repeat -> INFO TANDEM_REPEAT), `finddel vcf` (the same
`annotate` for a table refine did not write, the GFF3 beside the VCF, and `tandem_classes` -> INFO TR_CLASS: is the
event a copy-number change of the array, decided by its sequence), `finddel tandem` (whole-contig table),
bench/tr_class_vcf.py (TR_CLASS for any VCF).
Information only, never a filter: tandem events are not this project's targets (shuai 2026-09-30), but an array
at a breakpoint is the reader's warning that the placement among copies is a convention and, when the array
outruns the reads, that no read can prove which copies changed. No fallback: a missing `trf` binary is an error."""
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

MAX_UNIT = 2000                               # TRF's MaxPeriod ceiling
TRF_PARAMS = ("2", "7", "7", "80", "10", "50")  # match mismatch indel PM PI minscore (TRF's recommended set)
TRF_BIN = os.environ.get("FINDDEL_TRF", "trf")
PM_TIE = 0.01    # TRF writes percent matches as an integer: two periods within 1 point align their copies equally
Z_BETTER = 3.0   # a period aligns better than its divisor / multiple only beyond this two-proportion z


@dataclass
class TandemRegion:
    start: int       # 1-based closed on the probed sequence
    end: int
    unit: int        # TRF consensus size
    copies: int      # TRF copy number, rounded
    identity: float  # TRF percent matches between adjacent copies / 100
    unit_seq: str    # TRF consensus pattern
    hor: Optional["TandemRegion"] = None   # the higher-order repeat this array is a block of, if any
    score: int = 0                         # TRF alignment score
    copies_f: float = 0.0                  # TRF copy number as reported

    def covers(self, pos: int, slack: int) -> bool:
        return self.start - slack <= pos <= self.end + slack


def require_trf() -> str:
    """The TRF binary, or a SystemExit naming the install (no fallback detector)."""
    path = shutil.which(TRF_BIN)
    if path is None:
        raise SystemExit(f"[finddel] Tandem Repeats Finder ('{TRF_BIN}') not found on PATH: "
                         "conda install -c bioconda trf=4.09.1 (or set FINDDEL_TRF to the binary)")
    return path


def run_trf(seq: str, max_unit: int = MAX_UNIT) -> list:
    """TRF's raw entries of one sequence (1-based closed), one TandemRegion each."""
    return run_trf_many({"s": seq}, max_unit).get("s", [])


def run_trf_many(seqs: dict, max_unit: int = MAX_UNIT) -> dict:
    """TRF once over several sequences (name -> sequence): name -> raw entries (1-based closed on that
    sequence). One process for a contig's every event window (tandem_classes), not one per record."""
    if max_unit > MAX_UNIT:
        raise ValueError(f"max_unit {max_unit} > {MAX_UNIT}: TRF reports nothing above its MaxPeriod ceiling")
    exe = require_trf()
    seqs = {k: v for k, v in seqs.items() if v}
    if not seqs:
        return {}
    with tempfile.TemporaryDirectory(prefix="finddel_trf_") as d:
        fa = os.path.join(d, "s.fa")
        with open(fa, "w") as fh:
            for name, seq in seqs.items():
                fh.write(f">{name}\n")
                for i in range(0, len(seq), 1_000_000):
                    fh.write(seq[i:i + 1_000_000] + "\n")
        res = subprocess.run([exe, fa, *TRF_PARAMS, str(max_unit), "-h", "-ngs"], cwd=d,
                             capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"trf exited {res.returncode}: {res.stderr[-1000:]}")
    out, cur = {}, None
    for ln in res.stdout.splitlines():
        if not ln:
            continue
        if ln.startswith("@"):
            cur = out.setdefault(ln[1:].split()[0], [])
            continue
        f = ln.split()
        s, e, cn, cons, pm, score = int(f[0]), int(f[1]), float(f[3]), int(f[4]), int(f[5]), int(f[7])
        cur.append(TandemRegion(s, e, cons, int(round(cn)), pm / 100.0, f[13], score=score, copies_f=cn))
    return out


def _near_multiple(big: int, small: int) -> bool:
    """big is m x small (m >= 2) within the drift of a diverged array: units of a 2 % array differ by ~1 %,
    so three units measure 2,993 for 1,000 and an absolute tolerance (2 m) would call it a new period."""
    m = round(big / small)
    return m >= 2 and abs(m * small - big) <= max(2, 2 * m, 0.01 * big)


def _overlap(a: TandemRegion, b: TandemRegion) -> int:
    return max(0, min(a.end, b.end) - max(a.start, b.start) + 1)


def _is_hor(big: TandemRegion, small: TandemRegion) -> bool:
    """`big` is a higher-order repeat of the array `small`: its period is at least twice the unit and not a
    near multiple of it (a multiple is a harmonic of the array itself), and its region holds the array and
    reaches past it by at least one unit (the non-array sequence of the higher-order unit)."""
    if big.unit < 2 * small.unit or _near_multiple(big.unit, small.unit):
        return False
    return (_overlap(big, small) >= 0.8 * (small.end - small.start + 1)
            and (big.end - big.start) - (small.end - small.start) >= small.unit)


def _aligns_better(big: TandemRegion, small: TandemRegion) -> bool:
    """big's copies align better than small's beyond TRF's integer rounding AND beyond sampling noise: a
    two-proportion z >= Z_BETTER over the bases each alignment compares (~ (copies - 1) x unit). Without the
    noise test a 2-point difference on a short alignment decided it (1331_C: 423 bp x 2.3 at 0.94 against the
    141 bp x 6.9 array at 0.92, z 1.4) and the array vanished; 397_C's 96 bp at 0.96 against 32 bp at 0.75 is z 8."""
    d = big.identity - small.identity
    if d <= PM_TIE:
        return False
    nb = max(1.0, (big.copies_f - 1) * big.unit)
    ns = max(1.0, (small.copies_f - 1) * small.unit)
    p = (big.identity * nb + small.identity * ns) / (nb + ns)
    se = (p * (1 - p) * (1 / nb + 1 / ns)) ** 0.5
    return se == 0 or d / se >= Z_BETTER


def _harmonics(ents: list) -> set:
    """Indices of entries another entry explains at a divisor / multiple period (rule 1). For two entries whose
    periods are near multiples, the one aligning its copies better stays: a true harmonic (TRF's 1,000 for a
    500 bp array) has the SAME percent matches as its fundamental - 24 harmonic pairs of the unit sweep, all
    within 1 point, which is TRF's integer rounding of pm - so the smaller period stays unless the larger aligns
    better beyond rounding and noise (`_aligns_better`): a sub-period whose copies align clearly worse (397_C:
    32 bp at 0.75 inside a 96 bp array at 0.96) is an internal motif of the larger unit and goes. The dropped entry must lie >= 0.8 inside the kept one. `ents` sorted by start;
    every overlapping pair is visited once (a whole-chromosome TRF table has tens of thousands of entries)."""
    out = set()
    for i, x in enumerate(ents):
        j = i + 1
        while j < len(ents) and ents[j].start <= x.end:
            y = ents[j]
            small, big, ks, kb = (x, y, i, j) if x.unit < y.unit else (y, x, j, i)
            if small.unit < big.unit and _near_multiple(big.unit, small.unit):
                if _aligns_better(big, small):
                    loser, winner, k = small, big, ks
                else:
                    loser, winner, k = big, small, kb
                if _overlap(winner, loser) >= 0.8 * (loser.end - loser.start + 1):
                    out.add(k)
            j += 1
    return out


@dataclass
class _Layers:
    arrays: list     # sorted by start; each with .hor set when it has one
    hors: list       # every entry that is some array's higher-order repeat
    arr_tree: object = None
    hor_tree: object = None


def _tree(regs):
    from intervaltree import IntervalTree
    return IntervalTree.from_tuples((r.start, r.end + 1, r) for r in regs)


def _layers(entries: list, min_unit: int, min_copies: int) -> _Layers:
    from intervaltree import IntervalTree
    ents = sorted((e for e in entries if e.unit >= min_unit), key=lambda e: (e.start, e.end))
    # 1. harmonics: a smaller-period entry covering >= 0.8 of it explains it
    drop = _harmonics(ents)
    ents = [e for k, e in enumerate(ents) if k not in drop]
    # 2. one period, overlapping: the best-scoring entry stays
    kept, kt = [], IntervalTree()
    for e in sorted(ents, key=lambda e: (-e.score, e.start)):
        if not any(abs(e.unit - o.data.unit) <= max(2, 0.01 * o.data.unit)
                   and _overlap(e, o.data) > 0.5 * (min(e.end - e.start, o.data.end - o.data.start) + 1)
                   for o in kt.overlap(e.start, e.end + 1)):
            kept.append(e)
            kt.addi(e.start, e.end + 1, e)
    # 3. arrays; 4. an entry that is the HOR of an array is not an array itself
    arrays = [e for e in kept if e.copies_f >= min_copies]
    at = _tree(arrays)
    hors = [e for e in kept if any(o.data is not e and _is_hor(e, o.data) for o in at.overlap(e.start, e.end + 1))]
    hor_ids = {id(h) for h in hors}
    arrays = [a for a in arrays if id(a) not in hor_ids]
    ht = _tree(hors)
    for a in arrays:
        mine = [o.data for o in ht.overlap(a.start, a.end + 1) if _is_hor(o.data, a)]
        a.hor = max(mine, key=lambda h: (h.end - h.start, -h.unit)) if mine else None
    arrays.sort(key=lambda r: (r.start, -r.end))
    return _Layers(arrays, hors, _tree(arrays), ht)


_CACHE: "OrderedDict[tuple, _Layers]" = OrderedDict()   # (len, sha1, min_unit, max_unit, min_copies) -> layers
_IDENT: "OrderedDict[int, tuple]" = OrderedDict()        # id(seq) -> (seq, (len, sha1)): a contig hashed once
_KEEP = 4


def _seq_layers(seq: str, min_unit: int, max_unit: int, min_copies: int) -> _Layers:
    """TRF run and its entries chosen once per sequence (refine / vcf probe every record of a contig with the
    same string object; another object with the same content is recognised by its sha1). The regions returned
    are shared between calls: read-only."""
    hit = _IDENT.get(id(seq))
    if hit is not None and hit[0] is seq:
        base = hit[1]
    else:
        base = (len(seq), hashlib.sha1(seq.upper().encode()).hexdigest())
        _IDENT[id(seq)] = (seq, base)
        while len(_IDENT) > _KEEP:
            _IDENT.popitem(last=False)
    key = base + (max(2, min_unit), max_unit, min_copies)
    L = _CACHE.get(key)
    if L is None:
        L = _layers(run_trf(seq.upper(), max_unit), max(2, min_unit), min_copies)
        _CACHE[key] = L
        while len(_CACHE) > _KEEP:
            _CACHE.popitem(last=False)
    return L


def tandem_at(seq: str, pos: int, *, min_unit: int = 2, max_unit: int = MAX_UNIT, min_copies: int = 3,
              slack: int = 5) -> Optional[TandemRegion]:
    """The tandem array containing 1-based `pos` (or ending / starting within `slack` of it), or None; its
    higher-order repeat, when there is one, in `.hor`. Several arrays at one base (different, non-harmonic
    periods): the best TRF score. No array but inside a HOR (1331_C: the spacer between two 141 bp arrays):
    the HOR itself.

    A VCF breakpoint of an event at an array sits one base OUTSIDE the array (POS = the base before a
    canonical deletion or insertion at the array start), which is what `slack` is for."""
    L = _seq_layers(seq, min_unit, max_unit, min_copies)
    here = [o.data for o in L.arr_tree.overlap(pos - slack, pos + slack + 1)]
    if here:
        return max(here, key=lambda a: (a.score, a.end - a.start))
    hs = [o.data for o in L.hor_tree.overlap(pos - slack, pos + slack + 1)]
    if hs:
        h = max(hs, key=lambda h: (h.end - h.start, -h.unit))
        return TandemRegion(h.start, h.end, h.unit, h.copies, h.identity, h.unit_seq, score=h.score,
                            copies_f=h.copies_f)
    return None


def scan(seq: str, *, min_unit: int = 2, max_unit: int = MAX_UNIT, min_copies: int = 3) -> list:
    """Every tandem array of `seq` (1-based closed, sorted by start; each with its HOR in `.hor`), for
    `finddel tandem` and the GFF3. Arrays of different, non-harmonic periods may overlap (TRF reports both)."""
    return _seq_layers(seq, min_unit, max_unit, min_copies).arrays


def _fmt(r: TandemRegion) -> str:
    return f"{r.start}-{r.end}:{r.unit}:{r.copies}:{r.identity:.3f}"


def annotate(seq: str, points) -> list:
    """The tandem repeats at one event's breakpoints, as `start-end:unit:copies:identity` entries (the VCF's
    INFO TANDEM_REPEAT). `points` are the 1-based breakpoints (POS, and END for an interval event); the probes
    of one array report it once. An array's higher-order repeat is a tandem repeat too, listed right after the
    array it holds (a larger period whose region contains it), once. Used by refine (column tandem_repeat) and,
    for a table refine did not write, by the VCF."""
    out, seen = [], []

    def _new(r):                                     # one repeat seen from two probes is reported once
        return not any(abs(r.unit - u) <= max(2, 0.01 * u) and
                       min(r.end, b) - max(r.start, a) + 1 > 0.5 * (r.end - r.start + 1) for a, b, u in seen)
    for p in points:
        reg = tandem_at(seq, int(p))
        if reg is None or not _new(reg):
            continue
        seen.append((reg.start, reg.end, reg.unit))
        out.append(_fmt(reg))
        if reg.hor is not None and _new(reg.hor):
            seen.append((reg.hor.start, reg.hor.end, reg.hor.unit))
            out.append(_fmt(reg.hor))
    return out


# ---- is the event a copy-number change of the array? (INFO TR_CLASS) ----------------------------------------------
# shuai 2026-09-30: "can we add a module to determine whether an indel is a VNTR?" - TANDEM_REPEAT says only that a
# breakpoint lies IN an array; the susan audit of 56 records at arrays found 37 copy-number changes and 14 that are
# not (IS elements into / beside an array, deletions running past its end). Decided by SEQUENCE, label only.

ALT_FLANK_MIN = 1000    # the ALT-haplotype window keeps at least this much reference each side of the event ...
ALT_FLANK_MAX = 20000   # ... and at most this (beyond it the window holds the event and its own array alone)
ID_TEST_MAX = 20000     # the identity of S against a unit it is NOT made of is reported up to this length


@dataclass
class TandemClass:
    cls: str                          # copy_number / sub_unit / whole_array / partial / in_array / untested
    unit: int = 0
    start: int = 0                    # the array, reference coordinates
    end: int = 0
    delta: float = 0.0                # copies gained (+) or lost (-): |S| / unit
    identity: Optional[float] = None  # S against the unit tandem (1 - edits / |S|)
    frac: Optional[float] = None      # the share of S that array units explain

    @property
    def kind(self) -> str:
        return "STR" if self.unit <= 6 else "VNTR"     # motif 2-6 bp STR, >= 7 bp VNTR (GIAB TR benchmark)

    def fmt(self) -> str:
        if self.cls == "untested":
            return "untested"
        idt = "." if self.identity is None else f"{self.identity:.3f}"
        fr = "." if self.frac is None else f"{self.frac:.3f}"
        dl = f"{self.delta:+.2f}" if self.cls in ("copy_number", "whole_array", "sub_unit") else "."
        return f"{self.cls}:{self.kind}:{self.start}-{self.end}:{self.unit}:{dl}:{idt}:{fr}"


def _budget(n: int, identity: float) -> int:
    """`bridge.error_budget(n, identity, reads=1)` - the upper tail P(Poisson(m) > k) < 1e-3 of the edits
    between one sequence and its error-free form, m = (1 - identity) n. error_budget sums the Poisson terms from
    exp(-m), which underflows to 0 once m > ~745 and then returns its loop cap (100,000: any sequence passes); a
    5.3 kb deletion judged against a 0.74 array (m 1,380) did. Above that point the same tail by the normal
    approximation (z 3.09 = the 1e-3 quantile)."""
    from .bridge import error_budget
    m = (1.0 - identity) * n
    if m < 500:
        return int(error_budget(n, identity, reads=1))
    return int(math.ceil(m + 3.09 * math.sqrt(m)))


def _unit_cost(s: str, unit_seq: str, k: int = -1) -> Optional[int]:
    """Edits of `s` as a stretch of the unit's tandem - any rotation, any length - or None above `k` (-1: no
    bound). The unit is tiled two copies past |s| so every phase fits inside (edlib infix, HW)."""
    import edlib
    t = unit_seq.upper() * (len(s) // len(unit_seq) + 3)
    d = edlib.align(s, t, mode="HW", task="distance", k=k)["editDistance"]
    return None if d < 0 else d


def _near(L: _Layers, p1: int, p2: int, slack: int) -> list:
    """Arrays and higher-order repeats at either breakpoint (within slack), each once."""
    out, seen = [], set()
    for tree in (L.arr_tree, L.hor_tree):
        for p in (p1, p2):
            for o in tree.overlap(p - slack, p + slack + 1):
                if id(o.data) not in seen:
                    seen.add(id(o.data))
                    out.append(o.data)
    return out


MIN_PART = 50           # the share of S units explain counts from the project's event floor (min_size 50) up


def _beats_shuffle(s: str, unit_seq: str, cost: int) -> bool:
    """S aligns to the unit tandem clearly better than its own bases shuffled do (same composition): an array whose
    copies are only ~0.6-0.75 alike admits ~30 % edits, close to what any sequence of its composition scores
    against a periodic tile (~0.45-0.55 identity), so the budget alone cannot tell units from unrelated sequence.
    Clearly = by Z_BETTER standard deviations of the shuffled cost (the module's significance bar)."""
    import random
    t = list(s)
    random.Random(len(s)).shuffle(t)
    # any shuffled cost above K passes (K - cost = Z sqrt K), so the alignment stops there
    k = int(math.ceil(((Z_BETTER + math.sqrt(Z_BETTER ** 2 + 4 * cost)) / 2) ** 2)) + 1
    c0 = _unit_cost("".join(t), unit_seq, k)
    return c0 is None or c0 - cost >= Z_BETTER * math.sqrt(max(c0, 1))


def _units_prefix(s: str, unit_seq: str, ident: float) -> int:
    """Longest prefix of `s` (searched over at most ID_TEST_MAX bases) that is a stretch of the unit's tandem within
    its error budget (binary search on the budget alone, which grows with the prefix), and then clearly better than
    its own bases shuffled (the whole-S test's two conditions; the shuffle is drawn once, for the prefix found)."""
    s = s[:ID_TEST_MAX]
    lo, hi = 0, len(s)
    while lo < hi:
        m = (lo + hi + 1) // 2
        if _unit_cost(s[:m], unit_seq, _budget(m, ident)) is not None:
            lo = m
        else:
            hi = m - 1
    if lo:
        c = _unit_cost(s[:lo], unit_seq, _budget(lo, ident))
        if c is None or not _beats_shuffle(s[:lo], unit_seq, c):
            return 0
    return lo


def _same_unit(a: TandemRegion, b: TandemRegion) -> bool:
    return abs(a.unit - b.unit) <= max(2, 0.01 * a.unit)


DUP_K_MAX = 4      # a duplication test reads S as 1..4 whole copies of the adjacent reference segment
DUP_UNIT_MIN = 7   # the module's VNTR border: a 2-6 bp unit with 2 copies is below TRF's minscore everywhere, and
                   # labelling every di-nucleotide microhomology beside a breakpoint would say nothing
DUP_CHUNK_MIN = 20  # a piece of S judged on its own must separate a copy (<= 4 of 20 edits at PM 80) from
                    # unrelated sequence (~10 of 20, measured ~0.5 identity): 20 bp is the shortest that does
DUP_PM = int(TRF_PARAMS[3]) / 100   # copies at least this alike (TRF's own PM 80, as a hard band): the copy identity
                                    # is what the test measures, so it cannot be the read identity alone as in _test_part


def _adjacent_copy_candidates(seq: str, pos: int, dl: int, ins: str, sid: float, slack: int, o: int) -> list:
    """Rule 5: the candidate TRF cannot provide. For each part of the event (deleted bases on the reference,
    inserted bases on the ALT) and each side, the reference segment of length u = |S| / k immediately LEFT of the
    anchor (seq[pos-u:pos]) or immediately RIGHT of the deleted interval (seq[pos+dl:pos+dl+u]) is S's unit when S
    aligns into its tandem within the error budget AND beats its own shuffle - `_test_part`'s two tests, so no new
    threshold. The region returned spans that reference copy plus S (2 copies on S's haplotype for k = 1), so
    `_test_part` finds one copy remaining and calls copy_number with delta +-k. Window coordinates for the ALT
    haplotype (`o` = the anchor base in the window, the insert = [o+1, o+|ins|]), reference coordinates for the
    deleted part. The smallest unit that passes is kept per side (the fundamental: S = [u][u] beside one copy of u
    passes at k = 2, not at k = 1)."""
    out = []
    n_seq = len(seq)
    for S, hap, s_id in ((ins, "alt", sid), (seq[pos:pos + dl].upper(), "ref", 1.0)):
        n = len(S)
        if n < MIN_PART:
            continue
        core = S[slack:n - slack] if n > 4 * slack else S
        # copies at least DUP_PM alike as a hard band (TRF's PM is one: a copy whose other half is random sequence
        # aligns at ~0.75 and must NOT pass, which a Poisson tail above 0.8 lets through), plus the reads' own errors;
        # and ALONG S: a whole-S identity cannot tell a uniformly diverged copy from two thirds of a copy beside a third
        # of unrelated sequence (susan 435_C DEL_41 quarters 1.0 / 1.0 / 0.62 / 0.69 at 0.79 overall, measured), so
        # every quarter of S (halves below 200 bp, down to 20 bp halves) must hold the band on its own - a duplication, not a partial copy
        band = int((1.0 - DUP_PM) * len(core)) + _budget(len(core), s_id)
        nq = 4 if len(core) >= 4 * MIN_PART else (2 if len(core) >= 2 * DUP_CHUNK_MIN else 1)
        q = len(core) // nq
        chunks = [core[i * q:(i + 1) * q if i < nq - 1 else len(core)] for i in range(nq)]
        for side in ("L", "R"):
            found = []
            for k in range(1, DUP_K_MAX + 1):
                u = n // k
                if u < DUP_UNIT_MIN:
                    break
                if side == "L":
                    if pos - u < 0:
                        continue
                    seg = seq[pos - u:pos].upper()
                else:
                    if pos + dl + u > n_seq:
                        continue
                    seg = seq[pos + dl:pos + dl + u].upper()
                c = _unit_cost(core, seg, band)
                if c is None or not _beats_shuffle(core, seg, c):
                    continue
                if any(_unit_cost(ch, seg, int((1.0 - DUP_PM) * len(ch)) + _budget(len(ch), s_id)) is None
                       for ch in chunks):
                    continue
                found.append((u, c, k, seg))
            if not found:
                continue
            u, c, k, seg = _fundamental(found, len(core))
            if hap == "alt":
                st, en = (o - u + 1, o + n) if side == "L" else (o + 1, o + n + u)
            else:
                st, en = (pos - u + 1, pos + dl) if side == "L" else (pos + 1, pos + dl + u)
            out.append((TandemRegion(st, en, u, k + 1, round(1 - c / max(1, len(core)), 4), seg,
                                     copies_f=float(k + 1)), hap))
    return out


def _fundamental(units: list, m: int) -> tuple:
    """Of the units S is made of ((unit, cost, ...) tuples), the smallest, unless a larger one explains S
    significantly better (the harmonic rule of _aligns_better on S itself: 397_C's 192 bp = 2 x 96, not 6 x its
    32 bp sub-motif). m = the aligned length the costs refer to."""
    units = sorted(units, key=lambda x: x[0])
    best = units[0]
    m = max(1, m)
    for cand in units[1:]:
        p1, p2 = 1 - best[1] / m, 1 - cand[1] / m
        pp = (p1 + p2) / 2
        se = (pp * (1 - pp) * 2 / m) ** 0.5
        if p2 - p1 > PM_TIE and (se == 0 or (p2 - p1) / se >= Z_BETTER):
            best = cand
            break
    return best


def _test_part(S, hap, lo, hi, cands, sid, slack):
    """One sequence S of the event, occupying [lo, hi] on haplotype `hap` (absent from the other). cands:
    (region, haplotype) of the arrays at the breakpoints of both haplotypes. Returns (class, region, haplotype,
    edits of S against the region's units or None, bases of S the units explain)."""
    n = len(S)
    # the breakpoints are compared within `slack` (a canonical placement, a read's 1 bp jitter): S's ends get
    # the same tolerance - 1 flank base in a deletion from an exact array is not a non-unit sequence
    core = S[slack:n - slack] if n > 4 * slack else S
    units = []
    for reg, h in cands:
        # S can be units of this array only when an array of S's haplotype is about that long (a deletion of
        # copies lies in the reference array, an insertion of copies in the ALT one). TRF's bounds can be
        # narrower than an imperfect array (108_C: a 65 bp deletion at a 9 bp unit whose TRF region is shorter),
        # so this only keeps Mb-scale sequence from being aligned against a 13 bp unit
        if n > ID_TEST_MAX and not (h == hap and reg.end - reg.start + 1 + 2 * slack >= n):
            continue
        c = _unit_cost(core, reg.unit_seq, _budget(len(core), reg.identity * sid))
        if c is not None and _beats_shuffle(core, reg.unit_seq, c):
            units.append((reg.unit, c, reg, h))
    if units:
        u, cost, reg, h = _fundamental(units, len(core))
        ub = _budget(u, reg.identity * sid)
        if n < u - ub:
            return "sub_unit", reg, h, cost, n
        # a copy must remain on the other haplotype: S's array minus S itself (on S's own haplotype), or the
        # array S is absent from
        own = max(0, min(hi, reg.end) - max(lo, reg.start) + 1) if h == hap else 0
        remaining = reg.end - reg.start + 1 - own
        return ("copy_number" if remaining >= u - ub else "whole_array"), reg, h, cost, n
    # not all units: how much of S do an array's units explain at its ends? (by S's own sequence: TRF aligns a
    # 20 kb array straight through a 500 bp foreign insert, so array coverage on the ALT haplotype says nothing
    # about what the insert is made of). An end counts when it alone reaches one unit and the event floor.
    best_part, best = None, None
    for reg, h in cands:
        idn = reg.identity * sid
        need = max(reg.unit, MIN_PART)
        pre = _units_prefix(S, reg.unit_seq, idn)
        suf = _units_prefix(S[::-1], reg.unit_seq[::-1], idn) if pre < n else 0
        bp = min(n, (pre if pre >= need else 0) + (suf if suf >= need else 0))
        # the whole-S test above is the authority on "all units": ends that would explain (nearly) all of S after
        # it refused are a borderline array (435_C: copies 0.69 alike, S = 36 bp of unit + 30 bp of other), not partial
        if bp >= n - 2 * slack:
            bp = 0
        if bp and (best_part is None or bp > best_part[1]):
            best_part = (reg, bp, h)
        if n <= ID_TEST_MAX:
            c = _unit_cost(S, reg.unit_seq)
            if best is None or c < best[1]:
                best = (reg, c, h)
    if best_part is not None:
        reg, bp, h = best_part
        return "partial", reg, h, None, bp
    reg, c, h = best if best else (cands[0][0], None, cands[0][1])
    return "in_array", reg, h, c, 0


def tandem_classes(seq: str, events, *, slack: int = 5) -> list:
    """Is each event a copy-number change of a tandem repeat? One TandemClass (or None: no array at the site on
    either haplotype) per event (pos, del_len, ins_seq, seq_identity): reference bases pos+1 .. pos+del_len
    replaced by ins_seq after the 1-based anchor `pos` (a VCF record's POS, REF, ALT); seq_identity = per-base
    accuracy of ins_seq (the supporting reads' identity: a read-derived ALT carries their errors; 1.0 for an
    assembled truth).

    S = the event's sequence on the haplotype that carries it (deleted reference bases / inserted bases). The
    arrays at the breakpoints are taken from BOTH haplotypes: the reference (the contig's TRF table, cached) and
    the ALT haplotype (TRF once over every event's window with the event applied) - an expansion from 2 to 5
    copies is an array on the ALT side only. S is made of an array's units when it aligns into the unit's tandem
    (any rotation; its ends trimmed by the breakpoint tolerance `slack`) within the Poisson error budget of the
    array identity x seq_identity (`_budget`, the project's error bar) AND clearly better than its own bases
    shuffled (`_beats_shuffle`). Classes:
      copy_number  S is units of the array (>= one unit), lies in it, >= one copy remains on the other haplotype
      whole_array  S is units but no copy remains: the whole array deleted, or a new array inserted
      sub_unit     S is units but shorter than one unit (a change inside one copy)
      partial      units explain S's ends (each counted end >= max(unit, 50 bp)), not all of S
      in_array     at an array, S is not its units (an element inserted into a microsatellite)
    A REP is copy_number when both parts are units of one array (delta = the net change).
    Rule 5 (module docstring): when the TRF arrays at the breakpoints do not call a part units (or there is none), S
    is also tried as k whole copies of the reference segment adjacent to it (`_adjacent_copy_candidates`): a plain
    duplication or its reversal is copy_number +-k although no haplotype holds 3 copies. The TRF arrays stay the
    authority whenever they call S units, so no label they give changes."""
    L = _seq_layers(seq, 2, MAX_UNIT, 3)
    n_seq = len(seq)
    wins, prep = {}, []
    for k, (pos, dl, ins, sid) in enumerate(events):
        pos, dl, ins = int(pos), int(dl), (ins or "").upper()
        ref_c = _near(L, pos, pos + dl + 1, slack)
        F = min(max(ALT_FLANK_MIN, 2 * max(dl, len(ins)) + slack), ALT_FLANK_MAX)   # room for 2 more copies
        a = max(1, min([pos - F] + [r.start for r in ref_c]))
        b = min(n_seq, max([pos + dl + F] + [r.end for r in ref_c]))
        wins[str(k)] = (seq[a - 1:pos] + ins + seq[pos + dl:b]).upper()
        prep.append((pos, dl, ins, float(sid) if sid else 1.0, ref_c, a))
    alt_tab = run_trf_many(wins)
    out = []
    for k, (pos, dl, ins, sid, ref_c, a) in enumerate(prep):
        o = pos - a + 1                               # the anchor base in the window
        AL = _layers(alt_tab.get(str(k), []), 2, 3)
        alt_c = _near(AL, o, o + len(ins) + 1, slack)
        cands = [(r, "ref") for r in ref_c] + [(r, "alt") for r in alt_c]
        if not dl and not ins:                        # nothing deleted, nothing inserted
            out.append(None)
            continue

        def to_ref(x):                                # window coordinate -> reference coordinate
            if x <= o:
                return a + x - 1
            if x > o + len(ins):
                return a + x - 1 - len(ins) + dl
            return pos

        def run(cs):
            ps = []
            if dl:
                ps.append((-1, dl, _test_part(seq[pos:pos + dl].upper(), "ref", pos + 1, pos + dl, cs, 1.0, slack)))
            if ins:
                ps.append((+1, len(ins), _test_part(ins, "alt", o + 1, o + len(ins), cs, sid, slack)))
            return ps

        unitish = ("copy_number", "sub_unit", "whole_array")
        parts = run(cands) if cands else []
        if not cands or any(p[2][0] not in unitish for p in parts):
            # rule 5: a part the TRF arrays do not call units may be a plain duplication of its neighbour
            extra = _adjacent_copy_candidates(seq, pos, dl, ins, sid, slack, o)
            if extra:
                parts2 = run(cands + extra)
                if not cands or sum(p[2][0] in unitish for p in parts2) > sum(p[2][0] in unitish for p in parts):
                    parts = parts2
        if not parts:                                 # no array at the breakpoints, no duplication
            out.append(None)
            continue
        res = []
        for sign, n, (cls, reg, h, cost, ubp) in parts:
            st, en = (reg.start, reg.end) if h == "ref" else (to_ref(reg.start), to_ref(reg.end))
            res.append((sign, n, cls, reg, st, en, cost, ubp))
        tot = sum(n for _, n, *_ in res)
        if len(res) == 1:
            sign, n, cls, reg, st, en, cost, ubp = res[0]
        else:                                         # REP: both parts units of one array -> the net change
            (_, nd, cd, rd, sd, ed, cod, ud), (_, ni, ci, ri, si, ei, coi, ui) = res
            same = _same_unit(rd, ri)
            reg, st, en = (rd, sd, ed) if nd >= ni else (ri, si, ei)
            cost = None if cod is None or coi is None else cod + coi
            if cd in unitish and ci in unitish and same:
                net = ni - nd
                cls = "copy_number" if abs(net) >= reg.unit - _budget(reg.unit, reg.identity) else "sub_unit"
                sign, n, ubp = (1 if net >= 0 else -1), abs(net), tot
            elif cd in unitish + ("partial",) or ci in unitish + ("partial",):
                cls, sign, n, ubp = "partial", (1 if ni >= nd else -1), abs(ni - nd), ud + ui
            else:
                cls, sign, n, ubp = "in_array", (1 if ni >= nd else -1), abs(ni - nd), 0
        out.append(TandemClass(cls, reg.unit, st, en, round(sign * n / reg.unit, 2),
                               None if cost is None else max(0.0, 1 - cost / max(1, tot)),
                               round(ubp / max(1, tot), 3)))
    return out


def _parse_entry(t: str):
    span, u, n, i = t.split(":")
    a, b = (int(x) for x in span.split("-"))
    return a, b, int(u), int(n), float(i)


def write_gff(path: str, fa, records=(), contigs=None) -> int:
    """Tandem repeats as GFF3 for a genome browser (Geneious imports it onto the sequence of the same name;
    1-based closed = GFF3's own convention). One `tandem_repeat` feature per array of every contig scanned
    (the records' contigs, or `contigs`), and per higher-order repeat (attribute higher_order_of = the arrays it
    holds). `records` are (contig, id, pos, end, [TANDEM_REPEAT entries]) of a VCF: probe and scan read the same
    TRF table, but an entry the scan does not list (a HOR reported for a spacer probe, a VCF written by an older
    detector) is added as its own feature so the GFF and the VCF never disagree, and every feature lists the IDs
    of the records whose TANDEM_REPEAT names it (attribute indels). Returns the number of features."""
    records = list(records)
    todo = list(dict.fromkeys(list(contigs or []) + [r[0] for r in records]))
    feats = {c: [] for c in todo}                    # [start, end, unit, copies, identity, hor_of_index or None]

    def _add(c, a, b, u, n, i, hor_of=None):
        for k, f in enumerate(feats[c]):
            if abs(f[2] - u) <= max(2, 0.01 * u) and min(f[1], b) - max(f[0], a) + 1 > 0.5 * (min(f[1] - f[0], b - a) + 1):
                return k                             # the same repeat, already a feature
        feats[c].append([a, b, u, n, i, hor_of])
        return len(feats[c]) - 1

    for c in todo:
        for r in scan(fa.fetch(c).upper()):
            k = _add(c, r.start, r.end, r.unit, r.copies, r.identity)
            if r.hor is not None:
                _add(c, r.hor.start, r.hor.end, r.hor.unit, r.hor.copies, r.hor.identity, hor_of=k)
    for c, _, _, _, entries in records:
        prev = None
        for t in entries:
            a, b, u, n, i = _parse_entry(t)
            is_hor = prev is not None and u > prev[2] and a <= prev[0] and b >= prev[1]   # listed after its array
            k = _add(c, a, b, u, n, i, hor_of=prev[5] if is_hor else None)
            prev = (a, b, u, n, i, k)
    hits = {c: [[] for _ in feats[c]] for c in todo}
    for c, rid, _, _, entries in records:          # a record is named on the features of its own entries
        for t in entries:
            a, b, u, n_, i = _parse_entry(t)
            k = _add(c, a, b, u, n_, i)
            if rid not in hits[c][k]:
                hits[c][k].append(rid)
    n = 0
    with open(path, "w") as fh:
        fh.write("##gff-version 3\n")
        for c in todo:
            fh.write(f"##sequence-region {c} 1 {fa.get_reference_length(c)}\n")
        for c in todo:
            ids = {}
            order = sorted(range(len(feats[c])), key=lambda k: (feats[c][k][0], -feats[c][k][1]))
            for k in order:
                n += 1
                ids[k] = f"TR{n}"
            for k in order:
                a, b, u, cp, i, hor_of = feats[c][k]
                name = (f"HOR_{u}bp_x{cp}" if hor_of is not None else f"TR_{u}bp_x{cp}")
                attrs = [f"ID={ids[k]}", f"Name={name}", f"unit={u}", f"copies={cp}", f"identity={i:.3f}"]
                if hor_of is not None:              # every array this higher-order repeat holds (1331_C: two)
                    held = [ids[j] for j in order if feats[c][j][5] is None and feats[c][j][2] < u
                            and feats[c][j][0] >= a - feats[c][j][2] and feats[c][j][1] <= b + feats[c][j][2]]
                    attrs.append("higher_order_of=" + ",".join(held or [ids[hor_of]]))
                if hits[c][k]:
                    attrs.append("indels=" + ",".join(hits[c][k]))
                fh.write(f"{c}\tTRF\ttandem_repeat\t{a}\t{b}\t{i:.3f}\t.\t.\t{';'.join(attrs)}\n")
    return n
