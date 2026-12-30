"""Bridge an insertion from its two clipped-tail groups (first step of iterative extension).

The reads leaving the reference at the left breakpoint (CLIP_R signals) carry the START of the inserted
sequence in their clipped tails; the reads re-entering at the right breakpoint (CLIP_L signals) carry its END.
Both tails are stored in reference orientation, so the insertion is  R_tail ... L_tail  and the two groups
overlap when a suffix of some R tail matches a prefix of some L tail. If they do, the insertion size is exact:
len(R) + len(L) - overlap. If not, the sum of the longest tails is only a lower bound (tails may still overlap
in the unknown middle only after further extension).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import mappy

from . import confseq, platform


@dataclass
class Bridge:
    size: int
    seq: str
    overlap: int
    identity: float
    r_read: str
    l_read: str
    dangle_r: int = 0     # unaligned bases between the overlap and the END of the R tail
    dangle_l: int = 0     # unaligned bases between the START of the L tail and the overlap (cut from `seq`, M173)
    r_start: int = 0      # where the overlap begins on the R tail (seq[:r_start] is the R tail's own part)
    l_end: int = 0        # where the overlap ends on the kept L part (= overlap; seq[r_start + l_end:] is the L tail beyond it)
    flank_dangle_r: int = 0   # M34: dangle_r bases that ARE the host flank past the L breakpoint (the R walk crossed the insert)
    flank_dangle_l: int = 0   # M34: dangle_l bases that ARE the host flank before the R breakpoint (cut from `seq`)

    @property
    def overlap_seq(self) -> str:
        """The overlapping bases as the joined sequence carries them (the L tail's reading of them)."""
        return self.seq[self.r_start:self.r_start + self.overlap]


def _is_flank(dangle: str, flank: str, side: str, min_identity: float) -> bool:
    """M34: are the dangling bases the host flank? `side` "L": the dangle is the START of the L tail, compared
    with the END of the flank before the R breakpoint; "R": the dangle is the END of the R tail, compared with the
    START of the flank after the L breakpoint. Whole-dangle alignment (edlib NW) within one read's error budget
    at `min_identity`; no length floor (a > slack random match within the budget has the budget's own 1e-3)."""
    if not flank or not dangle or len(flank) < len(dangle):
        return False
    import edlib
    ref = flank[-len(dangle):] if side == "L" else flank[:len(dangle)]
    budget = int(max((1.0 - min_identity) * len(dangle), error_budget(len(dangle), min_identity, reads=1)))
    d = edlib.align(dangle.upper(), ref.upper(), mode="NW", task="distance", k=budget)["editDistance"]
    return 0 <= d <= budget


def _suffix_prefix(r_tail: str, l_tail: str, min_overlap: int, min_identity: float, slack: int = 50,
                   flank_l: Optional[str] = None, flank_r: Optional[str] = None) -> Optional[tuple]:
    """Return (overlap_len, identity, r_start, l_end, dangle_r, dangle_l, flank_dangle_r, flank_dangle_l) if a
    SUFFIX of r_tail matches a PREFIX of l_tail. A match inside either tail is a shared repeat, not a join; up to
    `slack` unaligned bases are allowed at each edge for read-end noise (50 bp since 2026-09-17, shuai; HiFi read
    ends do not need the former 200). M34 (2026-10-01): a longer dangle is accepted when it IS the host flank at
    the other breakpoint (`flank_l` = the reference before the R breakpoint, `flank_r` = the reference after the
    L breakpoint): the walk crossed the whole insert and entered the flank by less than the landing test sees
    (500 bp); such a dangle is closure evidence, not a refusal, and is reported in the flank_dangle slots.

    The overlap's identity is compared with `min_identity` as observed (hifi) or over the both-confident columns (ont,
    `confseq.stat_hit`); the identity the function returns is the observed one."""
    if len(r_tail) < min_overlap or len(l_tail) < min_overlap:
        return None
    idx = mappy.Aligner(seq=r_tail, preset=platform.active().map_preset)
    best = None
    conf = confseq.active()
    for h in idx.map(l_tail):
        if h.strand != 1:
            continue
        ident = h.mlen / max(h.blen, 1)
        d_r, d_l = len(r_tail) - h.r_en, h.q_st
        fd_r = fd_l = 0
        if d_r > slack and _is_flank(r_tail[h.r_en:], flank_r, "R", min_identity):
            fd_r = d_r
        if d_l > slack and _is_flank(l_tail[:h.q_st], flank_l, "L", min_identity):
            fd_l = d_l
        reaches_r_end = d_r <= slack or fd_r
        starts_at_l_begin = d_l <= slack or fd_l
        if not (reaches_r_end and starts_at_l_begin and (h.r_en - h.r_st) >= min_overlap):
            continue
        if conf:
            # ont (B1, and B2 through `bridge_tails`): the overlap's identity over the both-confident columns, the cut
            # unchanged; `ident` (returned) stays the observed identity
            bar_ok = confseq.stat_hit(h, l_tail, r_tail, keep_big=True).passes(min_identity)
        else:
            bar_ok = ident >= min_identity
        if bar_ok:
            cand = (h.r_en - h.r_st, ident, h.r_st, h.q_en, d_r, d_l, fd_r, fd_l)
            if best is None or cand[0] > best[0]:
                best = cand
    return best


def bridge_tails(r_tails: dict[str, str], l_tails: dict[str, str], min_overlap: int = 300,
                 min_identity: float = 0.98, max_pairs: int = 25, slack: int = 50,
                 flank_l: Optional[str] = None, flank_r: Optional[str] = None) -> Optional[Bridge]:
    """Try the longest R tails against the longest L tails; return the best bridge or None.

    r_tails / l_tails: read_id -> clipped sequence (reference orientation). flank_l / flank_r: the host flank
    before the R breakpoint / after the L breakpoint, when known (M34: a dangle that is flank is cut, not refused).

    The junction is the aligned overlap, so the joined allele is the R tail up to where the overlap starts
    (`r_start`) and the L tail FROM where the overlap starts (`d_l` = `_suffix_prefix`'s q_st): whatever the L tail
    carries before its alignment is cut, as the R tail's bases after its alignment (`d_r`) always were. That head is
    one of two things, both reported and both cut: read-end junk below `slack` (dangle_l = d_l, flank_dangle_l = 0)
    or the host flank before the R breakpoint that the L walk crossed into (M34; dangle_l = flank_dangle_l = d_l);
    a head that is neither is refused by `_suffix_prefix`. M173 (2026-10-14): the join had cut only the verified
    flank (`l[fd_l:]`), so up to `slack` bases of junk sat inside the allele between the R part and the overlap, the
    size was long by that much, and `overlap_seq` / `r_start` (the window of the M145 repeat-copy test and the M147
    meeting-reads count) began `d_l` bases early, on the junk. `l_end` is where the overlap ends on the KEPT part of
    the L tail (`seq[r_start + l_end:]` is what the L tail adds beyond the overlap)."""
    R = sorted(r_tails.items(), key=lambda kv: -len(kv[1]))[:max_pairs]
    L = sorted(l_tails.items(), key=lambda kv: -len(kv[1]))[:max_pairs]
    best = None
    for rid, r in R:
        for lid, l in L:
            hit = _suffix_prefix(r, l, min_overlap, min_identity, slack, flank_l=flank_l, flank_r=flank_r)
            if hit is None:
                continue
            ov, ident, r_st, l_en, d_r, d_l, fd_r, fd_l = hit
            seq = r[:r_st] + l[d_l:]   # r up to where the overlap starts, then the l tail from where it starts
            b = Bridge(size=len(seq), seq=seq, overlap=ov, identity=round(ident, 4), r_read=rid, l_read=lid, dangle_r=d_r, dangle_l=d_l,
                       r_start=r_st, l_end=l_en - d_l, flank_dangle_r=fd_r, flank_dangle_l=fd_l)
            if best is None or b.overlap > best.overlap:
                best = b
    return best


# _same_allele is a pure function of its arguments and the same pairs recur: a read's window is the same at every
# breakend of a group whose junction it is nearest to, so the far tails of one read set are clustered again at each of
# those breakends, and molecules.allele_clusters clusters near sides of the same reads per far cluster (fp d100_none,
# 2026-10-08: 126 of 462 calls repeated a pair already judged, 4.4 s of mappy work inside a tandem array). Keys are
# digests of the two tails, never the tails.
_SAME_ALLELE_MEMO: dict = {}
_SAME_ALLELE_MEMO_MAX = 200000


def _same_allele(a: str, b: str, side: str, min_identity: float, slack: int) -> bool:
    """Memoized `_same_allele_uncached` (the comment above)."""
    import hashlib
    h = hashlib.blake2b(digest_size=20)
    h.update(len(a).to_bytes(8, "little")); h.update(a.encode())
    if confseq.is_masked(a):
        h.update(b"m"); h.update(a.packed)           # the verdict reads the mask: a masked tail is not its plain text
    h.update(len(b).to_bytes(8, "little")); h.update(b.encode())
    if confseq.is_masked(b):
        h.update(b"m"); h.update(b.packed)
    key = (h.digest(), side, min_identity, slack, confseq.active())
    hit = _SAME_ALLELE_MEMO.get(key)
    if hit is not None:
        return hit
    out = _same_allele_uncached(a, b, side, min_identity, slack)
    if len(_SAME_ALLELE_MEMO) >= _SAME_ALLELE_MEMO_MAX:
        _SAME_ALLELE_MEMO.clear()
    _SAME_ALLELE_MEMO[key] = out
    return out


def _same_allele_uncached(a: str, b: str, side: str, min_identity: float, slack: int) -> bool:
    """Two tails of the SAME side agree over their shared length, anchored at the breakpoint.

    Side R tails start at the breakpoint (compare prefixes); side L tails end at it (compare suffixes).

    A tail shorter than 200 bp is below what map-hifi seeds, and this test used to answer False for it, so
    cluster_tails' promise (a short tail attaches to the first compatible cluster) never held: every 50-199 bp tail
    was an allele of its own. In the haplotype-first big-events (molecules.alleles_at, 2026-10-05) such one-read
    alleles of the two sides were then paired by distance into 2-read INS_PAIR rows beside the real insertion
    (prophage s1 881357: six carriers of a 29.7 kb prophage with 95-188 bp clips became three LOWER_BOUND rows,
    "tails are reference flank after trimming", next to its 34-read allele). The same test by edlib: the whole short
    tail, at the same identity bar, anchored within `slack` of the breakpoint end of the long one; below 50 bp (the
    smallest reportable insertion, `_tail_matches`) a tail stays on its own."""
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) < 200:
        if len(short) < 50:
            return False
        import edlib
        n = len(short)
        if side == "R":
            probe, target = short, long_[:n + slack]
        else:
            probe, target = short[::-1], long_[::-1][:n + slack]
        if confseq.active():
            # ont: the identity over the both-confident columns of the probe's placement, the cut unchanged (the
            # observed identity of two reads of one molecule is 0.94 to 0.98, DESIGN "Nanopore R10.4.1: read against
            # read over the both-confident columns"); the anchor is the placement's own start, as below
            res = edlib.align(probe.upper(), target.upper(), mode="HW", task="locations", k=confseq.edit_cap(n))
            return (res["editDistance"] >= 0 and res["locations"][0][0] <= slack
                    and _tail_stat(probe.upper(), target.upper()).passes(min_identity))
        res = edlib.align(probe.upper(), target.upper(), mode="HW", task="locations", k=int((1 - min_identity) * n))
        return res["editDistance"] >= 0 and res["locations"][0][0] <= slack
    idx = mappy.Aligner(seq=long_, preset=platform.active().map_preset)
    conf = confseq.active()
    for h in idx.map(short):
        if h.strand != 1:
            continue
        if not conf and h.mlen / max(h.blen, 1) < min_identity:
            continue
        if side == "R":
            anchored = h.q_st <= slack and h.r_st <= slack
        else:
            anchored = len(short) - h.q_en <= slack and len(long_) - h.r_en <= slack
        if not (anchored and (h.q_en - h.q_st) >= 0.9 * len(short)):
            continue
        # ont: the identity of the hit over the both-confident columns, the cut unchanged (same statistic as
        # `_suffix_prefix`); anchor and cover are not noise and are tested as before
        if not conf or confseq.stat_hit(h, short, long_, keep_big=True).passes(min_identity):
            return True
    return False


def cluster_tails(tails: dict[str, str], side: str, min_identity: float = 0.98, slack: int = 100) -> list[list[str]]:
    """Group same-side clipped tails into alleles (greedy, longest first). Returns lists of read ids, each list
    sorted longest tail first, clusters sorted by size then longest tail. Tails shorter than 200 bp join no cluster
    of their own but are attached to the first compatible one."""
    order = sorted(tails, key=lambda k: -len(tails[k]))
    clusters: list[list[str]] = []
    for rid in order:
        for cl in clusters:
            if _same_allele(tails[cl[0]], tails[rid], side, min_identity, slack):
                cl.append(rid)
                break
        else:
            clusters.append([rid])
    clusters.sort(key=lambda cl: (-len(cl), -len(tails[cl[0]])))
    return clusters


def error_budget(length: int, read_identity: float, p: float = 1e-3, reads: int = 2) -> float:
    """How many differences sequencing error alone puts between two reads of ONE element of `length` bases
    (`reads=1`: between one read and an error-free sequence, the junction graph's fits in finddel/graph.py).

    Each read errs at 1 - read_identity per base (signals.py measures that identity per read, event gap excluded),
    so the differences between two reads of one element are a sum of independent per-base events with mean
    m = 2 (1 - identity) L. What decides "same element or not" is the UPPER TAIL of that count, not its mean: over
    a 100 bp element the mean is a fraction of a base, yet pairs three bases apart occur in any set of twenty reads
    (measured at grid v3 main_af0.5_d50_s1: 23 reads of ONE 100 bp insertion, pairwise edit distances 0 / 1 / 2 / 3).
    Returns the smallest k with P(Poisson(m) > k) < p.

    The tail is summed in log space (M73, 2026-10-01): summing the terms from exp(-m) underflows to 0 once
    m > ~745 (a 37 kb element at identity 0.99 with two reads, a 75 kb read at 0.99 against a haplotype), the cdf
    then never reaches 1 - p and the old loop returned its cap 100,000, so above that length ANY two sequences
    were one element and any read fitted any haplotype. The mass below m - 12 sqrt(m) is < 1e-30 and cannot move
    the quantile; the sum starts there."""
    m = max(0.0, reads * (1.0 - read_identity) * length)
    if m == 0.0:
        return 0.0
    log_m, target = math.log(m), math.log1p(-p)
    k = max(0, int(m - 12.0 * math.sqrt(m)))
    log_cdf = -m + k * log_m - math.lgamma(k + 1)          # log P(X = k0)
    last = int(m + 12.0 * math.sqrt(m)) + 50
    while log_cdf < target and k < last:
        k += 1
        log_term = -m + k * log_m - math.lgamma(k + 1)
        hi, lo = max(log_cdf, log_term), min(log_cdf, log_term)
        log_cdf = hi + math.log1p(math.exp(lo - hi))
    return float(k)


def cluster_sequences(seqs: dict, min_identity: float = 0.98, read_identity: Optional[float] = None,
                      alt: Optional[dict] = None) -> list[list[str]]:
    """Group inserted sequences (read_id -> sequence) into alleles.

    Two reads carrying the SAME inserted element differ only by sequencing error; two different elements of the
    same length differ from their first divergent base, i.e. in a majority of their positions. The two scales are
    a factor of twenty apart, so what matters is that the bar sits between them at EVERY element length:

    * `min_identity` is the tolerance for real divergence between two carriers of one element (a strain differing
      by a per cent still carries the same element). As a fraction of the length it is the right shape for a long
      element and the wrong one for a short: on a 101 bp insertion it allows 2.0 differences, BELOW what two HiFi
      reads produce on their own, which split one 100 bp insertion into two identical "alleles" (grid v3
      main_af0.5_d50_s1, 18 + 5 reads, byte-identical ALTs).
    * `error_budget` is that missing floor, measured from the reads' own identity rather than assumed.

    `alt` gives a second reading of a read's sequence - the same insertion written at the row's position rather
    than at the read's own (finddel/normalize.insert_at) - and a pair counts as one element when it agrees under
    EITHER reading. The placement of the junction may not separate two reads of one element: at grid v4
    main_af1.0_d20_s6 the read that carries the insertion 7 bases early is 13 edits from the others as written and
    2 edits away once rotated into their frame. Nor may the rotation separate reads that already agree: susan
    108_C 1428235 has the same 1,868 bp element written 154 bases apart, where rotating by 154 is not the same
    molecule and only the sequences as written show that the two reads carry one element.

    Reads are joined by UNION-FIND over every pair within the bar, so "one element" is a property of the set and
    not of the order the reads arrive in. A greedy pass that only compares each read with the clusters that exist
    when it arrives is not the same thing and it was wrong on real data: at grid v4 main_af1.0_d30_s8 one 100 bp
    insertion has 296 of its 300 read pairs within the bar, yet the greedy pass left 22 + 3 reads in two clusters
    because the three joined a cluster of their own before the read that connects them was seen.
    Clusters are returned largest first, each with its longest sequence first."""
    ids = list(seqs)
    parent = {k: k for k in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def forms(k):
        f = [seqs[k]]
        if alt and isinstance(alt.get(k), str) and alt[k] != seqs[k]:
            f.append(alt[k])
        return f

    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            ra, rb = find(a), find(b)
            if ra != rb and any(_same_sequence(x, y, min_identity, read_identity)
                                for x in forms(a) for y in forms(b)):
                parent[ra] = rb
    groups: dict[str, list[str]] = {}
    for k in ids:
        groups.setdefault(find(k), []).append(k)
    clusters = [sorted(g, key=lambda k: -len(seqs[k])) for g in groups.values()]
    clusters.sort(key=lambda cl: (-len(cl), -len(seqs[cl[0]])))
    return clusters


def material_budget(length: int, read_identity: Optional[float], identity: float = 0.98) -> int:
    """The differences two CONSENSUS materials of one element may have, for alleles whose reads already told them
    apart (finddel/molecules.py `_two_materials`, `_same_events(by_reads=True)`, translocation `_same_material`):
    what sequencing error alone puts between two reads (`error_budget`, reads=2), never more than the allele bar
    (1 - identity) x length. A consensus carries no read errors, so the reads' noise is the honest tolerance; at a
    read identity <= ~0.99 that noise is wider than the bar (two reads at 0.985 differ by ~3 %), and a rule meant
    to keep two materials apart would join variants the bar itself separates (D7 review, 2026-10-08). Without a
    read identity the bar alone."""
    bar = int((1 - identity) * length)
    if read_identity is None:
        return bar
    return min(int(error_budget(length, read_identity, reads=2)), bar)


def same_material(a: str, b: str, read_identity: Optional[float], identity: float = 0.98, slack: int = 0) -> bool:
    """Two consensus materials are one element's: global edit distance (edlib NW) within `material_budget` of the
    longer, plus `slack` bases of junction noise the caller names (a TSD / homology moving bases between flank and
    insert). One verdict for every step that compares the materials of alleles their reads separated."""
    import edlib
    if not a or not b:
        return False
    k = material_budget(max(len(a), len(b)), read_identity, identity) + slack
    if abs(len(a) - len(b)) > k:
        return False
    d = edlib.align(a.upper(), b.upper(), mode="NW", task="distance", k=k)["editDistance"]
    return 0 <= d <= k


def _same_sequence(a: str, b: str, min_identity: float, read_identity: Optional[float]) -> bool:
    """One element read twice, or two elements? Global edit distance (edlib) against the wider of the two bars
    described in `cluster_sequences`, computed with that bar as edlib's `k` so a pair that cannot pass stops early
    instead of filling the whole DP table (these sequences reach 100 kb)."""
    import edlib
    n = max(len(a), len(b))
    budget = (1 - min_identity) * n
    if read_identity is not None:
        budget = max(budget, error_budget(n, read_identity))
    if abs(len(a) - len(b)) > budget:
        return False
    d = edlib.align(b, a, mode="NW", task="distance", k=int(budget))["editDistance"]
    return 0 <= d <= budget          # edlib returns -1 when the distance exceeds k


def _tail_stat(probe: str, target: str):
    """ont (B5a): `confseq.PairStat` of the probe's best placement in the target (edlib HW, task path). The edit distance
    is capped (`confseq.edit_cap`) so that a hopeless pair leaves edlib early."""
    return confseq.stat_edlib(probe, target, "HW", k=confseq.edit_cap(len(probe)))


def _tail_matches(tail: str, allele_seq: str, side: str, min_identity: float = 0.98, shift: int = 0) -> bool:
    """Does a clipped tail belong to this allele? R tails begin with the inserted sequence, L tails end with it.

    Compared over the insertion-facing n = min(len(tail), len(allele)) bases (shuai, 2026-09-18, grid v1's 38
    duplicate records): a clipped tail is the insertion PLUS the reference flank the read runs on into, so it is
    normally LONGER than the allele, and the old window `allele[:len(tail) + 100]` with `len(target) < 0.9 *
    len(tail)` rejected exactly those reads; they stayed in the site's clip row and became a BND / LOWER_BOUND /
    a bridged near-copy of the allele (1164055: tail 393 bp vs allele 300 bp; 131834: tails 5,896 + 5,438 bp vs
    3,000 bp, bridged into a second 2,999 bp "allele").

    `shift` = this clip cluster's breakpoint minus the allele's. Inside a micro-homology the aligner may leave a
    read's junction a few bases beside the allele's (finddel/normalize.insert_at), and the tail then carries that
    many reference bases past the insertion, or as many of the allele's bases fewer, at its junction-facing end.
    Both are answered by comparing `shift` bases less and taking them off that end: at grid v4 main_af1.0_d20_s6
    two reads clipped 7 bases early carry the allele's first 293 bases and none of its last 7, which is 7 edits in
    a 300 bp window where the bar is 6, so they were left over and closed as a second, 293 bp insertion.
"""
    if not allele_seq:
        return False
    import edlib
    k = min(abs(int(shift)), max(len(tail), len(allele_seq)))
    n = min(len(tail), len(allele_seq)) - k
    if n < 50:                      # the smallest reportable insertion; at 0.98 identity that is one edit
        return False
    if side == "R":
        start = k if shift < 0 else 0       # clipped early: the tail begins with reference bases, not the insert
        probe = tail[start:start + n]
        target = allele_seq[:min(len(allele_seq), n + k + 100)]
    else:
        stop = len(tail) - k if shift > 0 else len(tail)   # clipped late: the tail ends past the insertion
        probe = tail[max(0, stop - n):stop]
        target = allele_seq[max(0, len(allele_seq) - n - k - 100):]
    if confseq.active():
        # ont (B5a): the identity of the probe over the both-confident columns of its best placement in the allele's end
        # window, the cut unchanged (edlib path for every length: 0.26 s at 60 kb)
        return _tail_stat(probe, target).passes(min_identity)
    res = edlib.align(probe, target, mode="HW", task="distance")
    allowed = (1 - min_identity) * n
    return 0 <= res["editDistance"] <= allowed


def fitting_tails(tails: dict, seq: str, side: str, min_identity: float = 0.98) -> list[str]:
    """The reads of `tails` (read -> clipped tail, reference orientation) whose tail fits `seq` at the breakpoint
    end of `side` (R tails begin with the insert, L tails end with it), by `_tail_matches`."""
    return [k for k, t in tails.items() if _tail_matches(t, seq, side, min_identity=min_identity)]


def walk_agrees(closed: str, walk: str, side: str, min_identity: float = 0.99, min_overlap: int = 300,
                big: int = 50, slack: int = 50, aligner=None) -> tuple[bool, str]:
    """Does the OTHER side's walk agree with a closed insertion over everything it covers?

    A re-entry closure is one walk that landed at the partner breakpoint: it proves the walk crossed A version of
    the element, not that it crossed the carrier's (round 14, susan 3589_C:295710 - the R walk and the L walk of
    one site were two versions of an 85 kb element differing by a 722 bp IS, `bridge_tails` refused them as an
    overlap at 0.96 and the re-entry rule then accepted one of them). `overlap` closures encode agreement between
    the sides by construction; this is the same test for a re-entry closure. `side` is the WALK's side: an L walk
    ends at the right breakpoint and must be a suffix of `closed`, an R walk starts at the left one and must be a
    prefix; the walk may run past the other breakpoint (then only the part inside `closed` is tested) or stop
    short (then only what it covers is tested). Agreement = one + strand alignment anchored at the walk's
    breakpoint end, reaching the far end of the shorter sequence, with no insertion / deletion of >= `big` bases
    and identity (gaps included) >= `min_identity` - the walk's own recruitment bar. Returns (verdict, note); the
    note names the span, the identity or the first disagreement, in 1-based positions on `closed`. `aligner` is a
    prebuilt `mappy.Aligner(seq=closed,
                            preset=platform.active().map_preset)` for callers testing one closure against many walks.
"""
    lab = f"{side} walk ({len(walk)} bp)"
    if len(walk) < min_overlap or len(closed) < min_overlap:
        return True, f"{lab} too short to test"
    idx = aligner if aligner is not None else mappy.Aligner(seq=closed, preset=platform.active().map_preset)
    conf_on = confseq.active()

    def _phase(ov: str, adjacent: str) -> bool:
        """An overhang `ov` at the breakpoint end of one sequence that recurs in the OTHER sequence's aligned end
        (`adjacent`, its last / first 2 x len(ov) bases) is array PHASE, not content: inside a tandem array both the
        landing of a walk and the trimming of a tail are placed to within a unit (grid v4 long_af0.3_d30_s1: a
        100 kb insertion whose L breakpoint lies in a 60 bp x 60 array, the R walk's closed sequence 103 bases
        longer at that end than the L walk). Tested at the walk's identity bar; an overhang of other sequence has
        no copy there and refuses the closure."""
        d = len(ov)
        if d <= slack:
            return True
        if len(adjacent) < d:
            return False
        if conf_on:      # ont (B5b `_phase`): the identity over the both-confident columns at the walk's own cut
            return _tail_stat(ov, adjacent).passes(min_identity)
        import edlib
        allowed = (1 - min_identity) * d
        return edlib.align(ov, adjacent, mode="HW", task="distance")["editDistance"] <= allowed

    best = None
    for h in idx.map(walk):
        if h.strand != 1:
            continue
        if side == "L":
            dc, dw = len(closed) - h.r_en, len(walk) - h.q_en
            anchored = _phase(closed[h.r_en:], walk[max(0, len(walk) - 2 * dc):]) and _phase(walk[h.q_en:], closed[max(0, len(closed) - 2 * dw):])
        else:
            anchored = _phase(closed[:h.r_st], walk[:2 * h.r_st]) and _phase(walk[:h.q_st], closed[:2 * h.q_st])
        if anchored and (best is None or h.r_en - h.r_st > best.r_en - best.r_st):
            best = h
    if best is None:
        return False, f"{lab} does not align to the closed sequence at its breakpoint end"
    h = best
    span = f"insert {h.r_st + 1}-{h.r_en}"
    r = h.r_st
    q = h.q_st
    for n, op in (h.cigar or []):
        # ont: the `big` bar is applied to what is READ from confident bases (`confseq.indel_confident_size`): a gap counts
        # where its gap point and the other sequence's flanks are confident, with its size as the confident bases of its
        # own; an error burst (gap point inside Phred < 20 bases, an insertion of mostly unconfident bases) says nothing.
        # mins f_40k_45k (Nanopore): the 44,860 bp L walk began with ONE read's tail whose 55 bp and 33 bp "deletions" have
        # their gap points inside 52 and 20 unconfident bases; the literal refusal stopped the closure with the gap-free
        # R walk of the same allele. A gap that is read but under `big` confident bases is left out of the identity like
        # an unread one (`keep_big=False` below): `pair_from_cigar` charges only events under `big`, so it cannot charge
        # it with its confident bases; no second rule is added. hifi keeps the unconditional refusal.
        if op in (1, 2) and n >= big and (not conf_on or confseq.indel_confident_size(walk, closed, q, r, n, op) >= big):
            what = "insertion" if op == 1 else "deletion"
            return False, f"{lab} has a {n} bp {what} at insert {r + 1}"
        if op != 1:
            r += n
        if op != 2:
            q += n
    ident = h.mlen / max(h.blen, 1)
    if conf_on:
        # ont (B5b): the value the bar reads is the identity over the both-confident columns; the note prints it with the
        # number of columns it rests on (and the observed identity beside it)
        # every gap >= big that reached here is unread or under `big` confident bases (the loop above refused the others):
        # it is left out of the columns like a small unconfident indel, not charged as `keep_big` would
        st = confseq.stat_hit(h, walk, closed, keep_big=False)
        shown = f"{st.text()}; observed {ident:.4f}"
        if not st.passes(min_identity):
            return False, f"{lab} aligns over {span} at identity {shown} < {min_identity}"
        ident = st.value()
    else:
        shown = f"{ident:.4f}"
    if not conf_on and ident < min_identity:
        return False, f"{lab} aligns over {span} at identity {shown} < {min_identity}"
    if side == "L":
        reaches = h.q_st <= slack or h.r_st <= slack
        miss = f"differs before insert {h.r_st + 1} ({h.q_st} bp of the walk unaligned)"
    else:
        reaches = len(walk) - h.q_en <= slack or len(closed) - h.r_en <= slack
        miss = f"differs after insert {h.r_en} ({len(walk) - h.q_en} bp of the walk unaligned)"
    if not reaches:
        return False, f"{lab} agrees over {span} only ({shown}) and {miss}"
    return True, f"{lab} agrees over {span} ({shown})"
