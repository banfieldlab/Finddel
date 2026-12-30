"""Iterative two-sided extension of an insertion that no read spans.

Seeds: the longest clipped tail on each side (reference orientation): R = sequence entering the insertion at
the left breakpoint, L = sequence leaving it at the right breakpoint. The insertion is R ... L.
Each round we extend R to the right and L to the left with reads from a pool (all raw reads of the sample plus
the clipped reads of the site), then test whether R and L overlap (bridge). A stop applies to the side that hit
it; the other side keeps walking and the bridge is retried every round, with one exception: a walk that landed at
the partner breakpoint (`_reentry`) already spans the insert, so the bridge is not retried and the site closes only
when the other walk lands as well (shuai, 2026-09-22: the corroboration must reach the closure).

Rule (shuai, 2026-09-17), one read per side per round:
- recruit: the last `tip_len` bp of the seed are mapped against the minimizer index of the whole read pool; every
  read sharing >= min(min_overlap, len(seed)) matching bases is a candidate (no cap on their number);
- qualify: the read aligns to the seed at >= min_identity (0.99), the alignment reaches the seed end, and the
  overlap is FULLY aligned: the read starts inside the tip (no unaligned prefix) or it matches the whole tip.
  A read with unaligned sequence inside its overlap with the seed is another haplotype and is dropped;
- choose: reads matching the whole tip first, then identity, then matching length; the chosen read's whole
  overhang is the extension. No consensus, no confirming read, no fork detection: a fork is decided by the same
  ordering. Round 28, item 2 (M161): at a site whose frequency the pool estimates below `consensus_af` the choice is
  made among the reads whose overhang the other qualifying overhangs corroborate (`_choose_agreeing`); the walk's
  bases are otherwise the chosen reads' bases until the final `polish_assembled`, which at such a site votes
  without the reads placed better elsewhere in --ref. A per-round vote over each appended stretch was tried and
  removed: measured on 172 INS / REP truth events it moved no ALT toward the truth and one away.
Stops, each covering one measurable failure mode:
- shared_sequence: the number of whole-tip matches exceeds depth_ratio x the carrier depth, where the carrier
  depth is MEASURED in the same pool as the number of reads spanning the breakpoint junction (reference flank +
  insertion start, a sequence only the carrier genome has). The tip then exists in far more genomes than the
  carrier and no read can tell whose copy we are on (94_C:265664: 1,587 identical whole-tip matches at a site of
  2-5 carriers walked 210 kb along another genome). The verdict is about the tip the brake measured: the walk
  stops there. Whether the two walks MET is decided by reads, not by the brake's history (round 28, item 3, shuai
  2026-10-11; before, 2026-09-22's rule refused every overlap with a brake-stopped walk): an overlap running through
  a brake-stopped tip is a meeting when the stopped side has >= closure_min host carriers at its junction
  (`carrier_depth`, M146's placement rule: the junction is this contig's) AND >= closure_min reads cross the meeting
  window on the joined haplotype (`meeting_evidence`: `haplotype.meeting_reads`, each read with no better placement
  anywhere in --ref). M162 (strain_v1): the inserted sequence also lives in another genome of the mixture, the
  brake trips rightly and the two walks' 3,164 bp meeting was refused. susan 3589_C stays refused: its L junction
  has 0 host carriers (the 2 "carriers" were a relative's reads, M146), so the brake-stopped L tip and the R walk
  that arrived 76 kb later from another genome meet in nobody's molecule. A refused meeting leaves the shorter
  walk as the bound; a stopped side's landing is judged by the re-entry rule;
- enters_reference: the walk's tip has become host (`walk_off`: a collinear chain of placed host blocks of its own
  contig holds the last tip_len bases); the side stops, cut where its material ends, the host is its far anchor
  (re-entry AT the partner breakpoint is a landing instead; a host block inside the insert is walked through);
- no_growth, max_len, max_rounds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, Optional

import mappy

from . import platform
from . import confseq
from .confseq import ConfSeq, mask_of
from .bridge import bridge_tails, Bridge, walk_agrees, _tail_matches
from .pool import overlap_is_shared

RC = str.maketrans("ACGTacgt", "TGCAtgca")


def revcomp(s: str) -> str:
    return s.translate(RC)[::-1]


def is_own(pool, rid: str) -> bool:
    """Part C (2026-10-09, shuai: "foreign reads extend, never vote"): may this read enter a census? A read of the
    pool's own sample may; a read another sample contributed (`ReadPool.add_sources` / `add_foreign_fasta`) only
    extends. A pool without provenance (a plain dict in unit tests, a ReadPool with no source) holds own reads only,
    so every count is what it was before cross-sample sources existed."""
    own = getattr(pool, "own", None)
    return True if own is None else own(rid)


def _own_only(pool, reads: dict) -> dict:
    """The own reads of {id: sequence} (the identity mapping on a pool without provenance)."""
    if getattr(pool, "own", None) is None:
        return reads
    return {k: v for k, v in reads.items() if pool.own(k)}


def _molecule(read_id: str) -> str:
    """The read a candidate comes from: a site's clipped tail (`tailR:<read>` / `tailL:<read>`, extend_insertion's
    site_reads) is a piece of the pool read <read>, not another molecule."""
    rid = str(read_id)
    return rid.split(":", 1)[1] if rid.startswith(("tailR:", "tailL:")) else rid


class Overhang(NamedTuple):
    read_id: str
    seq: str            # read sequence past the seed end, in seed orientation
    identity: float     # mlen / blen of the alignment to the seed
    match_len: int      # aligned seed bases
    full_tip: bool      # the alignment covers the whole recruitment tip
    brake_hit: bool = True   # the alignment covers the brake window (the last min(tip_len, read-length quantile) bases)
    r_en: int = 0            # the seed base after the alignment's last (0-based, exclusive); set by `_overhangs(leave=True)` only
    cut: int = 0             # the seed bases from its end that the walk drops before appending `seq` (`_private_tip`); 0 = none


@dataclass
class ExtendResult:
    seed_r: str
    seed_l: str
    rounds: int
    bridged: Optional[Bridge]
    log: list = field(default_factory=list)   # (round, side, extension_bp, n_full_tip, n_candidates, n_overhangs, identity)

    used: set = field(default_factory=set)
    status: str = ""                          # bridged / reentry / enters_reference@ / shared_sequence / no_growth / max_len / max_rounds / repeat_seed_unanchored
    anchored: dict = field(default_factory=dict)      # side -> reference flank used to anchor a repeat seed (round 14)
    refused_overlaps: list = field(default_factory=list)   # (round, overlap bp, merged bp, seeds' sum then, why): overlaps inside a repeat copy or a brake-stopped tip, refused
    braked: dict = field(default_factory=dict)  # side -> (brake window bp, reads over it, cap) where the high-copy brake stopped the walk
    reentry_seq: Optional[str] = None
    reentry_side: Optional[str] = None        # "both": each walk landed at its partner breakpoint and they agree
    landed: dict = field(default_factory=dict)  # side -> the closed sequence its walk landed with (frozen there)
    reentry_support: list = field(default_factory=list)   # the other side's site reads whose tails fit the closure
    reentry_note: str = ""                    # how the other side corroborated it (tails, walk span, identity)
    refused: list = field(default_factory=list)   # (side, len_closed, note): landings the other side contradicted; ("bridge", side, note): the overlap with a brake-stopped walk
    carrier_depth: dict = field(default_factory=dict)   # side -> reads spanning the breakpoint junction in the pool
    far_anchor: dict = field(default_factory=dict)      # side -> (contig, r_st, r_en, strand) of the host the walk walked off into (`walk_off`)
    # side -> (contig, pos): the host position a walk-off named (R: the first host base entered; L: the last host base
    # before the walk's material), recorded where `far_anchor` is, on a plus-strand walk-off only (a divergent relative
    # names none; a minus-strand walk-off is an inversion junction, no re-entry, ladder D1); the pairing of
    # walked one-sided breakpoints looks for the partner there (part B, 2026-10-09)
    reentry_at: dict = field(default_factory=dict)
    contested: dict = field(default_factory=dict)        # side -> why a walk-off names no position (`contested_entry`, review M2)
    one_sided: Optional[str] = None                       # "R" / "L": a one-sided breakpoint's single walk (no partner)
    circle_depth: Optional[int] = None                    # reads across the element's END -> core -> START junction (M56)
    # every pool read that qualified as an overhang in some round (aligned to the seed tip at >= min_identity over the
    # whole overlap): read_id -> dict(side, round, identity, match_len, full_tip, chosen). Written by the CLI so the
    # reads supporting a site never have to be found again (shuai, 2026-09-17)
    recruited: dict = field(default_factory=dict)
    cut_tips: list = field(default_factory=list)          # (round, side, donor read, bases dropped, walk length after, read that went on, the dropped bases in walk orientation): a donor's private end dropped (`_private_tip`)
    closure_reads: Optional[int] = None                   # reads crossing the meeting window of a bridge accepted through a brake-stopped tip (round 28)
    brake_note: str = ""                                  # how a brake-stopped side's meeting was proven (round 28)
    freq_est: Optional[float] = None                      # the site's frequency estimated in the pool: carriers / (carriers + reads through the reference junction) (round 28, item 2)
    @property
    def size(self) -> Optional[int]:
        return self.bridged.size if self.bridged else None

    @property
    def lower_bound(self) -> int:
        if self.one_sided:
            # one walk, no partner: the walked tail is the bound (a walk-off's note in `refused` is no refused landing)
            return len(self.seed_r) if self.one_sided == "R" else len(self.seed_l)
        # after a refused re-entry one walk has crossed the whole insertion and the other contradicts it: the sum
        # of two walks over one interval is no bound, the shorter one holds under either version (round 14); the
        # same after an overlap refused at a brake-stopped tip (the other walk went on through shared sequence)
        if self.refused:
            return min(len(self.seed_r), len(self.seed_l))
        total = len(self.seed_r) + len(self.seed_l)
        if self.refused_overlaps:
            # the walks DO overlap, inside a repeat copy: whether the copies are the same (insert = the merged
            # sequence) or not (longer), the merged length is the shortest molecule both walks fit, and the sum
            # counts the overlap twice (IS-family grid 55094: seeds 1695 + 757 over a 1,450 bp element, bound 2452).
            # Sequence the walks added AFTER the last refusal is not part of that overlap (a persisting overlap is
            # refused again every round, updating the record), so it counts in full (code review, 2026-09-22).
            merged, then = self.refused_overlaps[-1][2], self.refused_overlaps[-1][3]
            return min(total, merged + max(0, total - then))
        return total


def _overhangs(seed: str, pool: dict[str, str], min_overlap: int, min_identity: float, min_ext: int,
               tip_slack: int, tip_len: int = 5000, anchor_len: int = 0, min_flank: int = 500,
               brake_tip: Optional[int] = None, leave: bool = False) -> list[Overhang]:
    """Reads that align to the right end of `seed`, agree with it over their whole overlap, and continue past it.

    Where a read has several qualifying alignments the best by (full_tip, identity, match_len) is kept.
    `anchor_len` > 0: the first `anchor_len` bases of `seed` are reference flank put in front of a repeat seed
    (round 14, `repeat_seed_anchor`), and a read qualifies only when it spans >= `min_flank` of that flank - the
    junction only the carrier genome has. `brake_tip`: the window the shared-sequence brake counts coverage of
    (`brake_hit`), min(tip_len, a read-length quantile of the pool), so the brake asks for what the reads can give.

    The identity compared with `min_identity` is the observed one (hifi) or, on ont, the identity over the both-confident
    columns of the read and the seed (`confseq.stat_hit`); `Overhang.identity` (ranking, log) stays the observed one.

    `leave` (`_private_tip` only): every read that passes the same bars over the part of the seed it aligns to is
    returned, whether or not its alignment reaches the seed end and whether or not it continues (`min_ext` is not
    asked); `Overhang.r_en` is where its alignment ends and `seq` what its own sequence holds past the alignment end."""
    idx = mappy.Aligner(seq=seed, preset=platform.active().map_preset)
    conf = confseq.active()          # ont: the bar reads the identity over the both-confident columns (confseq.stat_hit)
    ragged = platform.active().ragged_ends
    need = min(min_overlap, len(seed))
    tip_start = max(0, len(seed) - tip_len)
    brake_start = max(0, len(seed) - brake_tip) if brake_tip else tip_start
    out = []
    for rid, s in pool.items():
        best = None
        for h in idx.map(s):
            reach = len(seed) - h.r_en <= tip_slack
            if not reach and not leave:
                continue                                    # does not reach the seed end
            idt = h.mlen / max(h.blen, 1)
            match_len = h.r_en - h.r_st
            if match_len < need:
                continue
            if conf:
                # ont (E1): the identity over the columns where the read and the seed are both confident (the cut
                # unchanged); `idt` stays the observed
                # identity, the ranking key below and the one in recruited.tsv
                if not confseq.stat_hit(h, s, seed, keep_big=True).passes(min_identity):
                    continue
            elif idt < min_identity:
                continue
            q = s if h.strand == 1 else revcomp(s)
            q_st = h.q_st if h.strand == 1 else len(s) - h.q_en
            q_en = h.q_en if h.strand == 1 else len(s) - h.q_st
            full_tip = h.r_st <= tip_start + tip_slack
            if q_st > tip_slack and not full_tip:
                continue                                    # unaligned read prefix inside the overlap: other haplotype
            if anchor_len and h.r_st > anchor_len - min_flank:
                continue                                    # a repeat seed is walked only by reads anchored in the flank
            over = q[q_en + (len(seed) - h.r_en):] if reach or not leave else q[q_en:]   # skip the few seed bases past the alignment end
            if ragged:
                # ont: the read's unreadable end (`confseq.unreadable_end`) is not sequence evidence and must not be the
                # walk's tip: no statistic over both-confident columns can be decided on it, so no other read could
                # continue the walk (mins f_40k_45k: one read's 589 base end stopped the 40 kb allele's R walk,
                # `no_growth`). Dropped from the overhang only; the read still qualified above for what it covers.
                over = over[:max(0, len(over) - confseq.unreadable_end(q))]
            if len(over) < min_ext and not leave:
                continue
            cand = Overhang(rid, over, idt, match_len, full_tip, h.r_st <= brake_start + tip_slack, h.r_en if leave else 0)
            if best is None or (cand.full_tip, cand.identity, cand.match_len) > (best.full_tip, best.identity, best.match_len):
                best = cand
        if best:
            out.append(best)
    return out


def _private_tip(full: str, cand: dict, donor: str, piece_start: int, min_overlap: int, min_identity: float,
                 min_ext: int, tip_slack: int, tip_len: int, anchor_len: int, brake_tip: Optional[int]):
    """ont (`ragged_ends`): a walk whose last bases are ONE read's private end, not walk sequence. Returns
    (p, overhangs) or None; `p` is the walk length to cut to, `overhangs` those of the cut walk `full[:p]`.

    Mechanism (R10.4.1 reals, ladder/reports/ont_residual_losses_45f2eb8_2026-12-13.md 2a): the walk appends the WHOLE
    overhang of one read (the donor), and the donor's last tens to ~150 bases (an adapter remnant, homopolymer junk, the
    far half of a chimera: Phred >= 20 for most of them, so `confseq.unreadable_end` does not cut them) are held by no
    other read. Every other read of the molecule (19 to 22 at kpn 1169059) aligns up to the point p where the donor's
    private end begins and goes on for kb; none reaches the walk end (`_overhangs`: `len(seed) - h.r_en > tip_slack`),
    the round finds no overhang and the walk stops `no_growth`. `_choose` ranks a read by its identity over the TIP it
    shares with the walk, which says nothing about its overhang, so the donor is not better or worse than its 20 peers.

    Called only in a round in which no read qualifies at the walk end. The tip after p is the donor's private end when
      - LEAVERS exist: reads of other molecules than the donor that pass every bar an overhang passes over the part of the
        walk they align to (`_overhangs(leave=True)`: overlap, identity over both-confident columns, the unaligned-prefix
        rule, the repeat-seed anchor) and whose own sequence continues past the alignment end by >= `min_ext`;
      - no other read shares the tip: p is the furthest alignment end of any read of another molecule (a read that
        reaches the walk end, even one that stops there, or one that aligns further than the leavers, holds the tip:
        two versions exist and the walk has no right to switch, nothing changes);
      - p lies inside the donor's last appended piece (`piece_start`; a point further back is sequence earlier rounds
        built, a real divergence, not a private end);
      - >= 2 leavers of different molecules leave at p (within `tip_slack` of the furthest end), and the overhangs of
        the cut walk (the donor's molecule left out: it would win `_choose` by its identity over the tip, 1.0 against
        itself) agree with each other where they share >= `min_ext` bases (`_overhang_agrees`), in >= 2 molecules
        that lie over the cut walk's brake window (reads of this walk, not reads that start inside a repeat copy the
        piece runs through).
    ONE leaver against one donor is undecidable (two reads, two versions, no third to say which holds the molecule's
    sequence) and stays `no_growth`. The walk is cut to the leavers' earliest alignment end, so up to `tip_slack` shared
    bases are re-supplied by the leavers' overhangs rather than kept unverified.

    Round 1: the first sequence is big-events' consensus / the bridge fasta, no donor, `piece_start` is None: nothing is
    cut. An L walk is grown as the R walk of the reverse-complemented seed (`extend_insertion`), so the same code
    serves both sides. The shared-sequence brake is evaluated by `_round` on the leavers' overhangs after the cut like
    on any others. `unreadable_end` still trims each overhang's own unreadable end inside `_overhangs`."""
    hits = _overhangs(full, cand, min_overlap, min_identity, min_ext, tip_slack, tip_len, anchor_len=anchor_len,
                      brake_tip=brake_tip, leave=True)
    mol = _molecule(donor)
    others = [o for o in hits if _molecule(o.read_id) != mol]
    if not others:
        return None
    p_far = max(o.r_en for o in others)
    leavers = [o for o in others if o.r_en >= p_far - tip_slack and len(o.seq) >= min_ext]
    if len({_molecule(o.read_id) for o in leavers}) < 2:
        return None
    p = min(o.r_en for o in leavers)
    if p < piece_start:
        return None
    ov = _overhangs(full[:p], {k: v for k, v in cand.items() if _molecule(k) != mol}, min_overlap, min_identity, min_ext,
                    tip_slack, tip_len, anchor_len=anchor_len, brake_tip=brake_tip)
    # a leaver counts when it lies over the cut walk's brake window (`brake_hit`, the window the walk already uses to
    # say "this read lies over my tip"): a read that only STARTS inside the last stretch before p may be a read of
    # another copy of a repeat the donor's piece runs through (it shares the copy with the walk, leaves it where the
    # copy ends and agrees with the other reads of ITS locus), and cutting there would trade the molecule's own
    # sequence, held by one read, for another locus held by two
    ok = {_molecule(o.read_id) for o in ov if o.brake_hit and _overhang_agrees(o, ov, min_identity, min_shared=min_ext)}
    if len(ok) < 2:
        return None
    return p, [o._replace(cut=len(full) - p) for o in ov]


def _choose(overhangs: list[Overhang]) -> Overhang:
    """Whole-tip matches first, then identity, then matching length."""
    return max(overhangs, key=lambda o: (o.full_tip, o.identity, o.match_len))


def _overhang_agrees(o: Overhang, others: list, min_identity: float, min_shared: int = 500, probe: int = 5000) -> bool:
    """Round 28, item 2 (M161): does this read's overhang agree with the other qualifying reads' overhangs where they
    share sequence? `_choose` ranks a read by its identity over the TIP, which says nothing about the errors of its
    overhang: a read clean over the tip and 1.1 % wrong over the 11 kb it appends writes those errors into the walk,
    the two walks' overlap then falls below the bridge bar and the next round's recruits, aligned to the erroneous
    tip, fail the identity bar (strain_v1: 'no_growth after 7 rounds'). The overhang's first `probe` bases are
    compared (edlib NW) with each other overhang sharing >= min_shared of them; the read agrees when the median
    identity is >= min_identity. A read no other overhang covers is not contradicted (True). On ont (E2) each pair's
    identity is read over the both-confident columns of the two overhangs."""
    import edlib
    ids = []
    mol = _molecule(o.read_id)
    conf = confseq.active()
    for x in others:
        if _molecule(x.read_id) == mol:          # the read itself, or its own clipped tail: no second opinion
            continue
        n = min(len(o.seq), len(x.seq), probe)
        if n < min_shared:
            continue
        if conf:
            # ont (E2): the identity of the two overhangs over their both-confident columns. A pair edlib cannot align
            # within the speed bound is 0.0 (a disagreement); a pair that aligns but shares too few both-confident
            # columns says nothing and gives no opinion, like an overhang that does not cover this one (it entered
            # the median as 0.0 until 2026-12-13: one or two low-quality neighbours contradicted every read and
            # switched the guard off exactly where the reads are worst)
            st = confseq.stat_edlib(o.seq[:n], x.seq[:n], "NW", k=confseq.edit_cap(n))
            if st[0] is None and st[3] > 0:
                continue
            ids.append(st.value())
            continue
        r = edlib.align(o.seq[:n], x.seq[:n], mode="NW", task="distance")
        idt = 1.0 - r["editDistance"] / n
        ids.append(idt)
    if not ids:
        return True
    ids.sort()
    return ids[len(ids) // 2] >= min_identity


def _choose_agreeing(overhangs: list[Overhang], min_identity: float) -> Overhang:
    """`_choose` among the reads whose overhang the other reads corroborate (`_overhang_agrees`); every read
    contradicted = the plain choice (a data limit the per-column vote then meets as far as it can)."""
    # The answer is the first read, in `_choose`'s order, that the others corroborate: the reads are asked best first
    # and the first that agrees is returned. Asking every read first (n reads x n edlib alignments of 5 kb per round)
    # was 16 % of extend on a real genome (hotspring_2_692_L, 809,288 alignments for 46 choices); the choice is the
    # same one: `max` keeps the first of equal keys, and so does a stable descending sort.
    for o in sorted(overhangs, key=lambda o: (o.full_tip, o.identity, o.match_len), reverse=True):
        if _overhang_agrees(o, overhangs, min_identity):
            return o
    return _choose(overhangs)


def carrier_depth(pool, ref, contig: str, pos: int, seed: str, side: str, flank: int = 2000,
                  min_identity: float = 0.99, min_each: int = 500) -> Optional[int]:
    """Reads in the pool spanning the breakpoint junction: reference flank + start of the inserted sequence.

    Only the carrier genome has this junction, so its count is the carrier's depth in the SAME units as the
    per-round candidate counts. R side: `pos` is the last reference base before the insertion (1-based), the
    junction is ref[pos-flank, pos] + seed[:flank]. L side: `pos` is the first reference base after it, the
    junction is seed[-flank:] + ref[pos-1, pos-1+flank]. A read counts when its alignment covers >= min_each bases
    on both sides of the junction point at >= min_identity. None when the pool cannot be queried.

    M146 (2026-10-09, susan 3589_C 295680): "only the carrier genome has this junction" fails when a RELATIVE carries
    the same insert beside its own version of the flank, 0.3-1 % from the host's, which the 0.99 read bar admits.
    All 14 reads counted at 3589_C 295680 carry five substitutions in the 2 kb flank that none of the eight
    host reads spanning it carry; they are the reads of 94023_L's genome (the relative's flank is assembled there),
    the host has no read at that junction, and the depth of 14 raised the brake's cap to 70 so the walk from the
    relative's junction never stopped. A read is therefore a carrier only when its host-side bases are THIS
    contig's: no other sequence of the reference explains them with fewer edits (`_host_side_is_contig`, the
    placement rule of the audit and of round 17's anchors). A copy that fits equally (a hifiasm bubble of the same
    strain) leaves the read counted."""
    if ref is None or contig is None or pos is None or not hasattr(pool, "recruit"):
        return None
    if side == "R":
        left = ref.idx.seq(contig, max(0, pos - flank), pos) or ""
        right = seed[:flank]
    else:
        left = seed[-flank:]
        right = ref.idx.seq(contig, pos - 1, pos - 1 + flank) or ""
    host_lo = max(0, pos - flank) if side == "R" else pos - 1          # 0-based start of the probe's host part
    keep = (lambda read, h, j0, j1: _host_side_is_contig(ref, contig, read, h, j0, j1, side, host_lo, len(left)))
    return _junction_reads(pool, left, right, min_identity=min_identity, min_each=min_each, keep=keep)


def _query_at(h, r: int) -> int:
    """Query coordinate (forward strand of the read's orientation in the hit) of reference coordinate `r` inside a
    mappy hit, walked through its CIGAR."""
    rp, qp = h.r_st, 0
    for ln, op in h.cigar:
        if op in (0, 7, 8):
            if rp + ln >= r:
                return qp + (r - rp)
            rp += ln; qp += ln
        elif op == 1:
            qp += ln
        elif op in (2, 3):
            if rp + ln >= r:
                return qp
            rp += ln
    return qp


def _host_side_is_contig(ref, contig: str, read: str, h, j0: int, j1: int, side: str, host_lo: int, n_left: int) -> bool:
    """M146: are the read's host-side bases (those the junction alignment `h` puts on the probe's host part) best
    explained by `contig` itself? They are placed against the whole reference (`ref.idx`, map-hifi, primary and
    secondary chains); edits = NM + the segment bases a hit leaves unaligned. The read is another genome's when a
    hit on a different contig, or on this contig away from the probe's host interval, explains the same bases with
    FEWER edits. No hit on the host interval at all (a short segment the index does not seed) decides nothing: the
    read stays counted, as before M146."""
    # mappy: q_st / q_en are on the read's forward strand; the CIGAR walks the reference against the read in the
    # hit's orientation, i.e. against revcomp(read) from len - q_en on a minus-strand hit
    q, q0 = (read, h.q_st) if h.strand == 1 else (revcomp(read), len(read) - h.q_en)
    if side == "R":
        seg = q[q0:q0 + _query_at(h, j0)]
        r_lo, r_hi = host_lo + h.r_st, host_lo + j0
    else:
        seg = q[q0 + _query_at(h, j1):q0 + (h.q_en - h.q_st)]
        r_lo, r_hi = host_lo + (j1 - n_left), host_lo + (h.r_en - n_left)
    if len(seg) < 200:
        return True
    host_ed, other_ed = None, None
    for x in ref.idx.map(seg):
        ed = x.NM + (len(seg) - (x.q_en - x.q_st))
        if x.ctg == contig and x.r_st < r_hi and x.r_en > r_lo:
            host_ed = ed if host_ed is None else min(host_ed, ed)
        else:
            other_ed = ed if other_ed is None else min(other_ed, ed)
    if host_ed is None or other_ed is None:
        return True
    return host_ed <= other_ed


def _junction_reads(pool, left: str, right: str, mid: str = "", min_identity: float = 0.99, min_each: int = 500,
                    keep=None) -> Optional[int]:
    """Pool reads whose alignment to left + mid + right covers >= min_each bases on both sides of `mid` (the
    junction point when mid is empty) at >= min_identity. None when a side is shorter than min_each.
    `keep(read, hit, j0, j1)`: a further test a counted read must pass (carrier_depth's host placement, M146).
    The identity is the observed one (hifi) or, on ont (E3), the identity over the both-confident columns."""
    if len(left) < min_each or len(right) < min_each:
        return None
    junction = left + mid + right
    j0, j1 = len(left), len(left) + len(mid)
    if not hasattr(pool, "recruit"):
        seqs = dict(pool)                              # a plain dict pool (unit runs): every read is a candidate
    else:
        # own reads only: the count is this sample's molecule depth at the junction (part C: foreign reads never vote)
        ids = [rid for rid, _ in pool.recruit(junction, min_match=min_each) if is_own(pool, rid)]
        if not ids:
            return 0
        seqs = pool.get(ids)
    idx = mappy.Aligner(seq=junction, preset=platform.active().map_preset)
    conf = confseq.active()
    n = 0
    for rid_, s in seqs.items():
        for h in idx.map(s):
            if h.r_st <= j0 - min_each and h.r_en >= j1 + min_each and (
                    confseq.stat_hit(h, s, junction, keep_big=True).passes(min_identity) if conf else
                    h.mlen / max(h.blen, 1) >= min_identity):
                if keep is None or keep(s, h, j0, j1):
                    n += 1
                break
    return n


def element_circle_depth(pool, seed_r: str, seed_l: str, core: str = "", flank: int = 2000,
                         min_identity: float = 0.99, min_each: int = 500) -> Optional[int]:
    """Copies of the inserted element itself beyond the integrated carriers, counted where only they can be read:
    the element's END -> core -> START junction (M56, 2026-10-04). The R seed begins at the element's start, the L
    seed ends at its end (reference orientation), so seed_l[-flank:] + O + seed_r[:flank] is the junction a free
    circle O + body carries (one core, attP) and a tandem copy carries in the chromosome; an integrated carrier
    (hl O body O hr) does not, and neither does another genome that shares only part of the element. Same read
    test as carrier_depth. None when the pool cannot be queried or a seed is shorter than min_each."""
    if not hasattr(pool, "recruit") or not seed_r or not seed_l:
        return None
    return _junction_reads(pool, seed_l[-flank:], seed_r[:flank], mid=core, min_identity=min_identity, min_each=min_each)


def recruit_matching(pool, seq: str, exclude=None, min_match: int = 1000, min_identity: float = 0.99, min_aln: int = 1000,
                     tile: int = 5000, step: int = 4000) -> dict:
    """Every pool read that shares >= min_match bases with `seq` (queried in tiles) and aligns to it at >= min_identity
    over >= min_aln bp -> {read_id: sequence}. Used to save the carrier reads of a site once (one-sided tails, resolved
    inserts) so review never needs the pool again (shuai, 2026-09-17).

    A read is kept at the observed identity >= min_identity (hifi) or, on ont (E4), at the identity over the both-confident
    columns of the read and `seq`."""
    if not hasattr(pool, "recruit") or len(seq) < min(min_match, 300):
        return {}
    exclude = exclude or set()
    ids = set()
    # a short sequence (a 994 bp insert) cannot demand 994 MATCHING bases of a read with errors: scale both floors
    # to 90 % of its length (94_C:894280 recruited 1 of 36 carriers before this)
    mm = min(min_match, int(0.9 * len(seq)))
    min_aln = min(min_aln, int(0.9 * len(seq)))
    for i in range(0, max(1, len(seq) - tile + step), step):
        q = seq[i:i + tile]
        if len(q) < mm:
            continue
        for rid, _ in pool.recruit(q, min_match=mm, max_hits=None):
            if rid not in exclude:
                ids.add(rid)
    if not ids:
        return {}
    seqs = pool.get(ids)
    al = mappy.Aligner(seq=seq, preset=platform.active().map_preset)
    need = min_aln
    kept = {}
    conf = confseq.active()
    for rid, s_ in seqs.items():
        for h in al.map(s_):
            if h.mlen >= need and (confseq.stat_hit(h, s_, seq, keep_big=True).passes(min_identity) if conf else
                                   h.mlen / max(h.blen, 1) >= min_identity):
                kept[rid] = s_; break
    return kept


_BASE_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
_BIG_INDEL = 50          # the project's SV floor: a >= 50 bp indel is another allele, never a read error


def _vote(reads: dict, al, hap_len: int, lf: int, la: int, min_identity: float, min_anchor: int,
          conf: Optional["np.ndarray"] = None, hap: Optional[str] = None):
    """Place each read of {id: sequence} on the haplotype through its best primary alignment (one vote per read) and
    count its votes: (counts[5, L] rows A C G T deletion, bcov[L] reads covering the boundary after column i,
    insertions {boundary: {piece: n}}, placed {read: [(t_st, t_en, cigar)]}). The rules are `polish_assembled`'s.
    On hifi the edits a read may carry are (1 - min_identity) x aligned bases.
    `conf` (platform `confident_q` > 0; None on hifi, where nothing below runs): an int array [5, hap_len] that gets, in
    place, the votes cast by CONFIDENT read bases (the read's mask, `ConfSeq`; a plain str read counts as confident)
    in the same cells as `counts`, so `conf <= counts`. polish_assembled turns it into the polished allele's mask.
    `hap` (ont, E5a): the haplotype string `al` was built from, with its mask: a read is placed when its identity over the
    both-confident columns (`confseq.stat_hit`, big indels left out of both counts, as `NM - big` left them out) is >=
    `min_identity`. Required on ont."""
    import numpy as np
    both = confseq.active()
    if both and hap is None:
        raise ValueError("_vote on a platform with confident_q needs `hap`, the string `al` was built from (its mask)")
    placed: dict = {}
    counts = np.zeros((5, hap_len), dtype=np.int32)
    bcov = np.zeros(hap_len, dtype=np.int32)
    ins: dict[int, dict[str, int]] = {}
    for rid_, s_ in reads.items():
        hit = None                                     # one vote per read: its best primary alignment, so a split
        for h in al.map(s_):                           # read cannot vote a column twice through two hits
            if h.is_primary and (hit is None or h.mlen > hit.mlen):
                hit = h
        if hit is None or hit.r_en <= lf or hit.r_st >= lf + la:
            continue                                   # an alignment that never reaches the allele decides nothing
        h = hit
        alen = sum(ln for ln, op in h.cigar if op == 0)
        big = sum(ln for ln, op in h.cigar if op in (1, 2) and ln >= _BIG_INDEL)
        # identity over the aligned bases with the big indels excluded from NM's count; small indel bases stay in
        # the numerator only, a slightly harsher bar than mlen/blen, never a softer one
        if both:
            if alen < min_anchor or not confseq.stat_hit(h, s_, hap).passes(min_identity):
                continue
        else:
            allowed = (1.0 - min_identity) * alen
            if alen < min_anchor or getattr(h, "NM", 0) - big > allowed:
                continue
        placed[rid_] = [(h.r_st, h.r_en, h.cigar_str)]
        # M195 (part 3b, 2026-11-06): a read whose alignment LEAVES the haplotype inside the allele (>= _BIG_INDEL
        # query bases clipped beyond an alignment end that lies inside the allele) does not carry the allele and
        # votes nothing: it is placed (it may still cross a meeting window) but its bases are another molecule's. The
        # closed allele is assembled as the walk's material + the reference's copy of the junction overlap (M55's
        # core), and a host read anchored in the flank aligned on through that copy (its own bases) up to the
        # material; at iso_pair_v1 kpn E0019 (166 bp, 5 sites of the relative's copy) 21 such reads out-voted 9
        # carriers, the ALT kept the host's spelling and the exact suffix wrote the record 166 bp left of every read.
        clip_r = len(s_) - h.q_en if h.strand == 1 else h.q_st       # query bases beyond the alignment's target-right end
        clip_l = h.q_st if h.strand == 1 else len(s_) - h.q_en
        if (h.r_en < lf + la and clip_r >= _BIG_INDEL) or (h.r_st > lf and clip_l >= _BIG_INDEL):
            continue
        q = s_ if h.strand == 1 else revcomp(s_)
        qpos = h.q_st if h.strand == 1 else len(s_) - h.q_en
        r = h.r_st
        bcov[h.r_st: max(0, h.r_en - 1)] += 1
        for ln, op in h.cigar:
            if op == 0:                                # aligned block: one vote per column
                codes = np.frombuffer(q[qpos:qpos + ln].upper().encode(), dtype=np.uint8)
                idx = np.full(ln, -1, dtype=np.int64)
                for b, k in _BASE_CODE.items():
                    idx[codes == ord(b)] = k
                ok = idx >= 0
                np.add.at(counts, (idx[ok], np.arange(r, r + ln)[ok]), 1)
                if conf is not None:
                    okc = ok & mask_of(q[qpos:qpos + ln])
                    np.add.at(conf, (idx[okc], np.arange(r, r + ln)[okc]), 1)
                qpos += ln; r += ln
            elif op == 1:                              # insertion in the read
                # only an insertion strictly inside the alignment has anchored context on both sides; one at the
                # alignment's edge sits at a boundary bcov never counted for this read and neither votes nor
                # subtracts (code review 2026-09-27: the edge case drove bcov negative, which disabled the
                # majority test at that column)
                if h.r_st < r < h.r_en:
                    if ln < _BIG_INDEL:
                        d = ins.setdefault(r - 1, {})
                        piece = q[qpos:qpos + ln].upper()
                        d[piece] = d.get(piece, 0) + 1
                    else:
                        bcov[r - 1] -= 1               # another allele's insert: the read does not vote "nothing" either
                qpos += ln
            elif op in (2, 3):                         # deletion in the read
                if ln < _BIG_INDEL:
                    counts[4, r:r + ln] += 1
                else:                                  # another allele's deletion: those columns are not covered
                    bcov[max(0, r - 1): min(hap_len - 1, r + ln)] -= 1
                r += ln
            else:                                      # clips consume query only
                qpos += ln
    return counts, bcov, ins, placed


def _polish_mask(hap: str, dec, tops, cvotes, lf: int, la: int):
    """The mask of the allele columns [lf, lf + la) under the polish rule (ont): a DECIDED column is confident when its
    winning letter has at least 2 votes from confident read bases (`cvotes`, `_vote`'s `conf` cells in the same layout
    as the votes; a plain str read votes confident), or when the vote confirms an assembled base that was itself
    confident (a vote can add confidence to a base, it cannot take away what the read that wrote the base knew); an
    UNDECIDED column keeps the assembled base and its existing mask bit (`hap`'s). A column deleted by the vote has no
    entry in the result of the caller (it is dropped with its base)."""
    import numpy as np
    cols = np.arange(lf, lf + la)
    was = mask_of(hap)[lf:lf + la]
    same = np.frombuffer(b"ACGTN", dtype=np.uint8)[np.minimum(tops, 4)] == np.frombuffer(
        str(hap[lf:lf + la]).upper().encode("latin-1"), dtype=np.uint8)
    return np.where(dec, (cvotes[tops, cols] >= 2) | (same & (tops != 4) & was), was)


def polish_assembled(seq: str, pool, flank_l: str, flank_r: str, min_identity: float = 0.99,
                     min_anchor: int = 500, meet: Optional[tuple] = None,
                     counts: Optional[dict] = None, ref=None) -> tuple[str, Optional[str], Optional[int]]:
    """The assembled allele's bases are decided by the reads that carry it, column by column (M14's bridged form).

    A walk's sequence is a mosaic of single chosen reads, so a base only the chosen read got wrong - or a junction
    copy only the chosen read's haplotype lacks (543_C INS_6: the walk took a relative's read at the right junction
    and the ALT lost the 10-nt att-core copy) - survives into the ALT. Here the pool's reads are mapped onto
    flank_l + seq + flank_r and every column is put to a vote: a read votes through its best alignment (one hit per
    read, so a split read cannot vote a column twice) where that alignment reaches the allele and covers
    >= min_anchor aligned bases at >= min_identity, with indels >= 50 bp excluded from its identity AND from its
    votes (another allele's structural difference is not an error; an insertion at the very edge of an alignment
    has no anchored context and neither votes nor counts as covering that boundary). A strict majority of >= 2
    votes substitutes, deletes, or inserts; anything less keeps the assembled base, so the polish can only move
    the ALT toward what most fitting reads carry. Known exposure, shared with the walk itself: reads of a SISTER
    copy of the same family that fit this haplotype at >= min_identity vote too, so a private variant of this copy
    can only survive when its own carriers outnumber the sisters in the pool (the IS-family and repeat-seed grids
    measure this). flank_l ends at the last reference base before the allele, flank_r starts at the first reference
    base after it.

    `meet` = (start, end) of the two walks' meeting window in allele coordinates (an overlap closure: the bridge's
    overlap). M147 (2026-10-09): the reads that vote are the reads that hold this haplotype, so the closure's evidence
    is counted from them - `haplotype.meeting_reads`, the reads crossing every base of the window (MARGIN placed bases
    on each side, fewer than LARGE indel bases there; the weakest base decides) - and not from the overlap's length,
    which only says where the walks' single-read steps happened to end. Returns (polished allele, note, crossing
    reads) - note None when nothing changed; crossing None when no window was given or there is no pool.

    Cross-sample reads (part C, shuai 2026-10-09). Votes: the pool's OWN reads vote wherever one of them covers a
    column (an insertion boundary: wherever one covers the boundary); at a column no own read covers, the other
    samples' reads vote under the same majority rule (decision 4: a base a single chosen foreign read got wrong is
    corrected by the other foreign reads over it, which before kept the error: Sacchari-3 936453, one extra base
    the all-sample polish of window S3 had removed). Foreign reads never outvote own reads. Crossing: the reads
    crossing the meeting window are the closure's evidence whatever their sample (decision 3: "算"): the returned
    count is own + foreign, and `counts` (a dict, filled when given) gets {"own": n, "foreign": m} so CROSS_SAMPLE
    can say who corroborated the meeting, plus "foreign_reads" (the other-sample reads placed on the allele) when
    they decided a column or crossed the window. The censuses (carrier depth, the brake, circle depth, M57's copy proof)
    stay own-only. When the pool holds other samples' reads the note says which share of the allele the own and the
    foreign reads decided.

    `ref` (round 28, item 2; a low-frequency site): a read with a strictly better placement elsewhere in --ref
    (`_better_elsewhere`) is another genome's - a relative's version of the insert, which at a site with few carriers
    could out-vote them - and does not VOTE; it still counts for the crossing, which is the closure's evidence and is
    counted over every read that holds the haplotype (the reads that vote and the reads that prove the walks met are
    different questions). The voters are never narrowed to the walk's chosen overhang reads: those are a small subset
    of the reads carrying the haplotype, and with fewer voters more single-read errors pass the strict majority. This
    final vote is the only vote: a per-round vote over each appended stretch (the first form of item 2) was removed
    because, measured on 172 INS / REP truth events, it moved no ALT toward the truth and one away. The default path
    (ref None) is unchanged.
"""
    if not seq or pool is None:
        return seq, None, None
    import numpy as np
    from .haplotype import meeting_reads
    hap = flank_l + seq + flank_r
    reads = recruit_matching(pool, hap, min_identity=min_identity)
    dropped: set = set()
    if ref is not None and reads:
        al0 = mappy.Aligner(seq=hap, preset=platform.active().map_preset)
        for rid, s_ in reads.items():
            hit = None
            for h in al0.map(s_):
                if h.is_primary and (hit is None or h.mlen > hit.mlen):
                    hit = h
            if hit is not None and _better_elsewhere(ref, s_, hit, getattr(hit, "NM", 0)):
                dropped.add(rid)
    own_reads = _own_only(pool, reads)
    foreign_reads = {k: v for k, v in reads.items() if k not in own_reads}
    lf, la = len(flank_l), len(seq)
    L = len(hap)
    al = mappy.Aligner(seq=hap, preset=platform.active().map_preset)
    masked = platform.active().confident_q > 0         # the polished allele carries a mask (ont); hifi: nothing extra
    conf_o = np.zeros((5, L), dtype=np.int32) if masked else None
    conf_f = np.zeros((5, L), dtype=np.int32) if masked else None
    counts_o, bcov_o, ins_o, placed = _vote({k: v for k, v in own_reads.items() if k not in dropped}, al, L, lf, la,
                                            min_identity, min_anchor, conf=conf_o, hap=hap)
    voters_f = {k: v for k, v in foreign_reads.items() if k not in dropped}
    if voters_f:
        counts_f, bcov_f, ins_f, placed_f = _vote(voters_f, al, L, lf, la, min_identity, min_anchor, conf=conf_f, hap=hap)
    else:
        counts_f, bcov_f, ins_f, placed_f = np.zeros_like(counts_o), np.zeros_like(bcov_o), {}, {}
    # the crossing counts every read holding the haplotype, the non-voters included (their placements only)
    cross_po, cross_pf = dict(placed), dict(placed_f)
    if dropped and meet is not None:
        cross_po.update(_vote({k: v for k, v in own_reads.items() if k in dropped}, al, L, lf, la, min_identity, min_anchor, hap=hap)[3])
        cross_pf.update(_vote({k: v for k, v in foreign_reads.items() if k in dropped}, al, L, lf, la, min_identity, min_anchor, hap=hap)[3])
    cross_o = meeting_reads(cross_po, lf + meet[0], lf + meet[1]) if meet is not None else None
    cross_f = meeting_reads(cross_pf, lf + meet[0], lf + meet[1]) if meet is not None and cross_pf else 0
    crossing = None if cross_o is None else cross_o + cross_f
    if counts is not None:
        counts.update(own=cross_o, foreign=cross_f if meet is not None else None)
    # a column an own read covers is the own reads' to vote; elsewhere the foreign reads vote (decision 4)
    own_cov = counts_o.sum(axis=0) > 0
    votes = np.where(own_cov[None, :], counts_o, counts_f)
    cvotes = np.where(own_cov[None, :], conf_o, conf_f) if masked else None
    n = votes.sum(axis=0)
    top = votes.argmax(axis=0)
    win = votes.max(axis=0)
    decided = (n >= 2) & (win * 2 > n)
    xs_note = None
    if foreign_reads:
        dec = decided[lf:lf + la] if la else np.zeros(0, dtype=bool)
        oc = own_cov[lf:lf + la] if la else np.zeros(0, dtype=bool)
        f_own = float(np.count_nonzero(dec & oc)) / max(la, 1)
        f_for = float(np.count_nonzero(dec & ~oc)) / max(la, 1)
        if counts is not None and (f_for > 0 or cross_f):
            # review M3: the other-sample reads that placed on the allele contributed (they decided columns no own
            # read covers, or crossed the meeting window): CROSS_SAMPLE names them even when the walk used none
            counts["foreign_reads"] = set(cross_pf)
        xs_note = (f"{100 * f_own:.1f} % of the allele's columns decided by own reads, {100 * f_for:.1f} % by "
                   f"other-sample reads where no own read covers ({len(placed_f)} of {len(foreign_reads)} fitting)")
        if meet is not None:
            xs_note += f"; {cross_o} own and {cross_f} other-sample reads cross the meeting window"
    if len(placed) + len(placed_f) < 2:                # one fitting read decides no column
        return seq, xs_note, crossing
    hap_codes = np.frombuffer(hap.upper().encode(), dtype=np.uint8)
    # allele columns, vectorised: the decided ones take their winner ('' for a deletion), the rest keep the
    # assembled base; insertions (rare) are spliced in afterwards, at the winning boundaries
    cols = np.arange(lf, lf + la)
    dec = decided[cols]
    tops = top[cols]
    n_del = int(np.count_nonzero(dec & (tops == 4)))
    n_sub = int(np.count_nonzero(dec & (tops != 4) & (np.frombuffer(b"ACGTN", dtype=np.uint8)[np.minimum(tops, 4)] != hap_codes[cols])))
    bases = np.where(dec & (tops != 4), np.frombuffer(b"ACGTN", dtype=np.uint8)[np.minimum(tops, 4)], hap_codes[cols])
    bases[dec & (tops == 4)] = 0                       # deleted columns
    parts: list[str] = []
    n_ins = 0
    if masked:
        bmask = _polish_mask(hap, dec, tops, cvotes, lf, la)       # per allele column, before the deleted ones vanish
        pmasks: list = []
    # the allele = its columns plus the boundary insertions at both junctions (an insertion between flank and
    # allele is novel sequence, e.g. the att-core copy sits exactly at the right junction boundary); a boundary an own
    # read covers is the own reads' to vote, else the foreign reads'
    def ins_at(b_):
        own_b = b_ in ins_o or bcov_o[b_] > 0
        return (ins_o.get(b_), int(bcov_o[b_])) if own_b else (ins_f.get(b_), int(bcov_f[b_]))
    boundaries = sorted(b_ for b_ in set(ins_o) | set(ins_f) if lf - 1 <= b_ < lf + la and b_ >= 0)
    body = bases.tobytes().replace(b"\x00", b"").decode()
    keep = np.cumsum(bases != 0)                       # output length through each allele column
    if masked:
        kept_mask = bmask[bases != 0]                  # the mask of `body`, column by column
    prev = 0                                           # in output coordinates
    for b_ in boundaries:
        d_, cov_ = ins_at(b_)
        if not d_:
            continue
        piece, cnt = max(d_.items(), key=lambda kv: kv[1])
        if not (cnt >= 2 and cnt * 2 > max(cov_, cnt)):
            continue
        cut = 0 if b_ == lf - 1 else int(keep[b_ - lf])
        parts.append(body[prev:cut]); parts.append(piece); n_ins += 1
        if masked:
            pmasks.append(kept_mask[prev:cut]); pmasks.append(np.ones(len(piece), dtype=bool))   # a voted piece (>= 2 reads) is confident
        prev = cut
    parts.append(body[prev:])
    polished = "".join(parts)
    if masked:
        pmasks.append(kept_mask[prev:])
        polished = ConfSeq(polished, np.concatenate(pmasks) if pmasks else None)
    if polished == seq:
        # same bases: on a masked platform the votes may still have made some of them confident
        return (polished if masked else seq), xs_note, crossing
    note = (f"alt polished by {len(own_reads)} reads" + (f" + {len(placed_f)} other-sample reads" if placed_f else "")
            + f" ({n_sub} sub, {n_del} del, {n_ins} ins)")
    return polished, (f"{note}; {xs_note}" if xs_note else note), crossing


def _better_elsewhere(ref, read: str, h, edits: int) -> bool:
    """Is the read's aligned span explained by some locus of --ref with STRICTLY fewer edits than its placement on the
    haplotype (`edits` = the NM of that placement)? M146's rule for a whole aligned span: a tie keeps the read (a
    hifiasm bubble of the same strain), fewer edits elsewhere make it another genome's read. `h` is the read's hit on
    the haplotype (mappy); the span is the read's bases that hit covers, in the hit's orientation."""
    if ref is None:
        return False
    q = read if h.strand == 1 else revcomp(read)
    q0 = h.q_st if h.strand == 1 else len(read) - h.q_en
    seg = q[q0:q0 + (h.q_en - h.q_st)]
    if len(seg) < 200:
        return False
    for x in ref.idx.map(seg):
        if x.NM + (len(seg) - (x.q_en - x.q_st)) < edits:
            return True
    return False


def meeting_evidence(seq: str, meet: tuple, pool, flank_l: str, flank_r: str, ref=None, min_identity: float = 0.99,
                     min_anchor: int = 500) -> tuple[int, int]:
    """(reads of this genome crossing the meeting window, every read crossing it): the evidence that two walks met.

    Round 28, item 3. `seq` is the joined allele of a bridge, `meet` = (start, end) of the bridge's overlap in allele
    coordinates; the pool's reads (`recruit_matching`, own and other-sample: a read of another sample that crosses the
    meeting corroborates it, shuai 2026-10-09) are placed on flank_l + seq + flank_r by `_vote`'s rule (one primary
    hit per read, >= min_anchor aligned bases at >= min_identity with indels >= 50 bp left out) and counted by
    `haplotype.meeting_reads` (the weakest base of the window decides, M147). A read with a strictly better placement
    anywhere in --ref (`_better_elsewhere`) is another genome's and leaves the first count. A plain dict pool (unit
    runs) places every read it holds."""
    from .haplotype import meeting_reads
    if not seq or pool is None or meet is None:
        return 0, 0
    hap = flank_l + seq + flank_r
    reads = recruit_matching(pool, hap, min_identity=min_identity) if hasattr(pool, "recruit") else dict(pool)
    if not reads:
        return 0, 0
    lf = len(flank_l)
    both = confseq.active()
    al = mappy.Aligner(seq=hap, preset=platform.active().map_preset)
    placed: dict = {}
    placed_here: dict = {}
    for rid, s_ in reads.items():
        hit = None
        for h in al.map(s_):
            if h.is_primary and (hit is None or h.mlen > hit.mlen):
                hit = h
        if hit is None or hit.r_en <= lf or hit.r_st >= lf + len(seq):
            continue
        alen = sum(ln for ln, op in hit.cigar if op == 0)
        big = sum(ln for ln, op in hit.cigar if op in (1, 2) and ln >= _BIG_INDEL)
        nm = getattr(hit, "NM", 0)
        if both:      # ont (E5b): the same placement rule as `_vote` (E5a)
            if alen < min_anchor or not confseq.stat_hit(hit, s_, hap).passes(min_identity):
                continue
        else:
            allowed = (1.0 - min_identity) * alen
            if alen < min_anchor or nm - big > allowed:
                continue
        placed[rid] = [(hit.r_st, hit.r_en, hit.cigar_str)]
        if not _better_elsewhere(ref, s_, hit, nm):
            placed_here[rid] = placed[rid]
    o_st, o_en = lf + meet[0], lf + meet[1]
    return meeting_reads(placed_here, o_st, o_en), meeting_reads(placed, o_st, o_en)


def site_frequency(pool, ref, contig: Optional[str], a_pos: Optional[int], l_junction: Optional[int], carrier: dict,
                   min_identity: float = 0.99, flank: int = 2000, min_each: int = 500) -> Optional[float]:
    """The site's frequency as the pool sees it (round 28, item 2): per side, carriers / (carriers + the own reads
    spanning the REFERENCE across that breakpoint with >= min_each bases each side at >= min_identity), the mean over
    the sides that have both counts. `carrier` = carrier_depth's measured host carriers per side (M146's placement).
    An estimate for the walk's own use (which sites get the own-read consensus), not the VCF's AF, which vcf_out
    computes from the BAM at the final placement. None when nothing can be measured."""
    if ref is None or contig is None or pool is None:
        return None
    vals = []
    for side, pos in (("R", a_pos), ("L", l_junction)):
        c = carrier.get(side) if carrier else None
        if c is None or pos is None:
            continue
        cut = pos if side == "R" else pos - 1                 # 0-based: the reference junction point of that side
        left = ref.idx.seq(contig, max(0, cut - flank), cut) or ""
        right = ref.idx.seq(contig, cut, cut + flank) or ""
        r = _junction_reads(pool, left, right, min_identity=min_identity, min_each=min_each)
        if r is None or c + r <= 0:
            continue
        vals.append(c / (c + r))
    return sum(vals) / len(vals) if vals else None


def _majority(hap: str, counts, bcov, ins: dict, lf: int, la: int, conf=None) -> tuple[str, tuple]:
    """The polished allele columns [lf, lf + la) of `hap` under polish_assembled's rule, from one read set's votes
    (`_vote`'s counts / bcov / ins): a strict majority of >= 2 votes substitutes, deletes or inserts, anything less
    keeps the base. Returns (polished allele, (n_sub, n_del, n_ins))."""
    import numpy as np
    if la <= 0:
        return "", (0, 0, 0)
    n = counts.sum(axis=0)
    top = counts.argmax(axis=0)
    win = counts.max(axis=0)
    decided = (n >= 2) & (win * 2 > n)
    hap_codes = np.frombuffer(hap.upper().encode(), dtype=np.uint8)
    cols = np.arange(lf, lf + la)
    dec = decided[cols]
    tops = top[cols]
    letters = np.frombuffer(b"ACGTN", dtype=np.uint8)[np.minimum(tops, 4)]
    n_del = int(np.count_nonzero(dec & (tops == 4)))
    n_sub = int(np.count_nonzero(dec & (tops != 4) & (letters != hap_codes[cols])))
    bases = np.where(dec & (tops != 4), letters, hap_codes[cols])
    bases[dec & (tops == 4)] = 0
    body = bases.tobytes().replace(b"\x00", b"").decode()
    keep = np.cumsum(bases != 0)
    parts, prev, n_ins = [], 0, 0
    if conf is not None:                               # ont: the polish rule's mask (`_polish_mask`); None = hifi, a plain str
        kept_mask = _polish_mask(hap, dec, tops, conf, lf, la)[bases != 0]
        pmasks = []
    for b_ in sorted(b_ for b_ in ins if lf - 1 <= b_ < lf + la and b_ >= 0):
        d_ = ins.get(b_)
        if not d_:
            continue
        piece, cnt = max(d_.items(), key=lambda kv: kv[1])
        if not (cnt >= 2 and cnt * 2 > max(int(bcov[b_]), cnt)):
            continue
        cut = 0 if b_ == lf - 1 else int(keep[b_ - lf])
        parts.append(body[prev:cut]); parts.append(piece); n_ins += 1
        if conf is not None:
            pmasks.append(kept_mask[prev:cut]); pmasks.append(np.ones(len(piece), dtype=bool))
        prev = cut
    parts.append(body[prev:])
    out = "".join(parts)
    if conf is not None:
        pmasks.append(kept_mask[prev:])
        out = ConfSeq(out, np.concatenate(pmasks))
    return out, (n_sub, n_del, n_ins)


def _self_copy_pair(seq: str, copy_identity: float):
    """The longest direct copy of `seq` inside itself: ((a1, b1), (a2, b2), identity, repeats) with a1 < a2 and the
    copies disjoint, or None; `repeats` = every interval any direct self hit covers, overlapping hits included (the
    other units of a tandem array, whose period hit overlaps itself). minimap2 -x asm20 -DP on the sequence against
    itself: mappy cannot skip the diagonal (minimap2's -D recognises a self mapping by the query NAME, which mappy's
    map() does not take), and the diagonal chain masks every copy it contains (a 1.5 kb repeat inside a 16 kb allele
    is never reported)."""
    import os
    import subprocess
    import tempfile
    fd, fn = tempfile.mkstemp(suffix=".fa")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(f">s\n{seq}\n")
        out = subprocess.run(["minimap2", "-x", "asm20", "-DP", "-c", "--secondary=yes", "-N", "50", fn, fn],
                             capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(fn)
    best, repeats = None, []
    for line in out.splitlines():
        f = line.split("\t")
        qs, qe, rs, re_, nm, bl = int(f[2]), int(f[3]), int(f[7]), int(f[8]), int(f[9]), int(f[10])
        if f[4] != "+" or nm / max(bl, 1) < copy_identity:
            continue                        # the other strand, below copy identity
        repeats += [(qs, qe), (rs, re_)]
        if qs < re_:
            continue                        # overlapping copies (a tandem period): a repeat, not a copy pair
        if best is None or qe - qs > best[1][1] - best[1][0]:
            best = ((rs, re_), (qs, qe), nm / max(bl, 1))
    return None if best is None else (*best, repeats)


def collapsed_array(allele: str, pool, flank_left: str = "", flank_right: str = "", min_identity: float = 0.99,
                    closure_min: int = 2, slack: int = 50, min_unit: int = 100) -> Optional[str]:
    """Round 28, 5b (M12's fractional form, the repeat arena's A2): does a read carry a tandem junction INSIDE the
    allele that the allele lacks? A walk through a tandem array longer than the reads lands a unit short (the
    chosen read's overhang continues in whichever unit it came from) and the allele holds fewer units than the
    molecule; `unproven_self_copy` sees that only when the allele still holds two disjoint copies. Here the site's
    own reads are placed on flank + allele + flank: a read whose alignment leaves the allele at p and continues, with
    consecutive read bases, at q < p inside the allele (a back-jump of >= min_unit, two chains), or whose single
    alignment carries an insertion >= 50 bp inside the allele whose bases are the allele's own sequence beside the
    insertion point (one chain), carries a unit junction the allele cannot explain. >= closure_min such reads: the
    allele is a lower bound (returns the note). A back-jump from the allele's END to its START is NOT counted: the
    same reads come from a free circle of the element (M56, the circle test's INFO) and from an array collapsed to
    exactly one unit, which the reads alone cannot tell apart (stated limit; M12's one-unit form stays open).
    A read is placed at identity >= min_identity - 0.01 (ont, E6a: the identity over the both-confident columns)."""
    if not allele or pool is None or len(allele) < 2 * min_unit:
        return None
    import edlib
    hap = flank_left + allele + flank_right
    off, L = len(flank_left), len(allele)
    reads = recruit_matching(pool, hap, min_identity=min_identity) if hasattr(pool, "recruit") else dict(pool)
    reads = _own_only(pool, reads)
    if len(reads) < closure_min:
        return None
    al = mappy.Aligner(seq=hap, preset=platform.active().map_preset)
    inside = lambda a_, b_: a_ >= off - slack and b_ <= off + L + slack
    whole = lambda p_, q_: p_ >= off + L - slack and q_ <= off + slack        # END -> START: the circle / one-unit ambiguity

    def ident(h):                            # identity without the indels >= _BIG_INDEL (the insertion form IS such an indel)
        big = sum(ln for ln, op in h.cigar if op in (1, 2) and ln >= _BIG_INDEL)
        return h.mlen / max(h.blen - big, 1)

    both = confseq.active()
    n, units = 0, []
    for rid, s_ in reads.items():
        if both:     # ont (E6a): the identity over the both-confident columns, the big indels left out of both counts as `ident` does
            hits = [h for h in al.map(s_) if confseq.stat_hit(h, s_, hap).passes(min_identity - 0.01)]
        else:
            hits = [h for h in al.map(s_) if ident(h) >= min_identity - 0.01]
        found = None
        for h in hits:                       # one chain: an inserted copy of the adjacent allele sequence
            r = h.r_st
            for ln, op in h.cigar:
                if op == 1 and ln >= _BIG_INDEL and inside(r, r):
                    q = s_ if h.strand == 1 else revcomp(s_)
                    qpos = _query_at(h, r) + (h.q_st if h.strand == 1 else len(s_) - h.q_en)
                    piece = q[qpos:qpos + ln].upper()
                    for cand in (hap[max(0, r - ln):r], hap[r:r + ln]):
                        if len(cand) == ln and edlib.align(piece, cand, mode="NW", task="distance", k=int(0.05 * ln) + 1)["editDistance"] >= 0:
                            found = ("insertion", ln); break
                if found:
                    break
                if op in (0, 2, 3):
                    r += ln
            if found:
                break
        if found is None and len(hits) >= 2:  # two chains, consecutive on the read, the second BACK on the allele
            # every chain in the orientation of `hap` (a minus-strand hit's read coordinates reversed), sorted along
            # the read: the chain that comes first on the read comes first on the molecule, whatever the strand.
            # The two chains OVERLAP on the read by the stretch the allele holds at both places (the aligner
            # extends the first chain through the copy before the second begins): q2s < q1e by up to the fractional
            # copy, and the molecule continues from p_ = r1e at q_ = r2s + that overlap, so the jump is
            # (r1e - r2s) - (q1e - q2s). Each chain must add read bases of its own beyond the overlap.
            fwd = []
            for h in hits:
                q_st = h.q_st if h.strand == 1 else len(s_) - h.q_en
                q_en = h.q_en if h.strand == 1 else len(s_) - h.q_st
                fwd.append((q_st, q_en, h.r_st, h.r_en, h.strand))
            fwd.sort()
            for (q1s, q1e, r1s, r1e, st1), (q2s, q2e, r2s, r2e, st2) in zip(fwd, fwd[1:]):
                if st1 != st2 or q2s - q1e > slack or q2s - q1s <= slack or q2e - q1e <= slack:
                    continue
                ov = max(0, q1e - q2s)
                p_, q_ = r1e, r2s + ov
                if inside(min(p_, q_), max(p_, q_)) and p_ - q_ >= min_unit and not whole(p_, q_):
                    found = ("back-jump", p_ - q_); break
        if found:
            n += 1; units.append(found[1])
    if n < closure_min:
        return None
    units.sort()
    return (f"array_collapsed: {n} reads carry a tandem junction inside the allele that the allele lacks (a copy of "
            f"~{units[len(units) // 2]} bp the walk did not write): the molecule holds more units than the allele")


def unproven_self_copy(allele: str, pool, flank_left: str = "", flank_right: str = "", min_identity: float = 0.99,
                       copy_identity: float = 0.95, min_flank: int = 500, slack: int = 50, closure_min: int = 2):
    """M57 (2026-09-26): does an allele joined from two molecules hold a copy of itself whose number no read proves?

    A walk that reaches the end of an element that also circulates can follow the circle's reads into the element's
    start instead of into the host flank and go round again, and at a stretch two variants of the element share it
    can switch variant; the allele then holds the element twice. run2 cow_bioreactor_2 357_L: 82,296 bp = phage A
    with the whole of its variant B inside (0.96 over 30 kb, the walks met by 837 bp in a stretch both carry); soil_2
    1331_L: 65,758 bp = 2 x 32,876 bp at 0.998. The same holds for a tandem array longer than the reads (the repeat
    arena's A1 / A2: the walks or the tails meet inside it with a unit too few). The number of copies of a repeat is
    proven only by a read that spans the copy's repeat region (the copy and every repeat interval overlapping or
    abutting it: the other copy of a dimer, the other units of an array) together with the non-repeated sequence on
    each side, `min_flank` bp of it or all of it up to the next repeat interval, measured on host flank + allele +
    host flank.

    The allele is aligned to itself (asm20, direct strand, off the diagonal, >= `copy_identity`, the repeat-copy
    identity of `RefIndex`); for the longest disjoint copy pair, each copy's stretch is tested: longer than every read
    of the pool, or spanned by no read at >= `min_identity`, and the copy number is not proven. `pool`: a ReadPool
    (recruitment by the stretch) or {id: sequence}. Returns None (no copy, or both copies proven) or
    (note, (a1, b1), (a2, b2)): the copies in allele coordinates (0-based, end exclusive, a1 < a2). Without a copy pair,
    or with every copy proven, the reads are asked for a tandem junction the allele lacks (`collapsed_array`, round 28 5b); that verdict names
    no copies to cut ((0, 0), (len, len)): the walks stand as written and the site is a lower bound."""
    if len(allele) < 2 * min_flank:
        return None
    best = _self_copy_pair(allele, copy_identity)
    # round 28, 5b: no copy pair (or, below, every copy proven) still leaves the reads to ask for a unit junction the
    # allele lacks: a 1.5-unit allele of a collapsed array holds a proven disjoint copy pair (the half unit, twice)
    collapsed = lambda: collapsed_array(allele, pool, flank_left, flank_right, min_identity=min_identity, closure_min=closure_min)
    if best is None:
        note = collapsed()
        return None if note is None else (note, (0, 0), (len(allele), len(allele)))
    x1, x2, ident, repeats = best
    hap = flank_left + allele + flank_right
    off = len(flank_left)
    reps = [(a_ + off, b_ + off) for a_, b_ in repeats]
    longest = pool.length_quantile(1.0) if hasattr(pool, "length_quantile") else max((len(v) for v in _own_only(pool, pool).values()), default=0)
    why, tested = [], set()
    for lo, hi in ((x1[0] + off, x1[1] + off), (x2[0] + off, x2[1] + off)):
        # the repeat region: widen over every repeat interval that overlaps or abuts it (a gap of <= slack anchors
        # nothing); then take min_flank of the non-repeated sequence on each side, or all of it up to the next repeat
        # interval when that is closer (near set s3 227955: two IS copies 0.982 alike 294 bp apart, the 294 bp between
        # them is the unique sequence that places each; a read through [copy][294 bp] and one through [294 bp][copy]
        # prove the arrangement)
        changed = True
        while changed:
            changed = False
            for a_, b_ in reps:
                if a_ < lo and b_ >= lo - slack:
                    lo, changed = a_, True
                if b_ > hi and a_ <= hi + slack:
                    hi, changed = b_, True
        before = max((b_ for a_, b_ in reps if b_ < lo), default=None)
        after = min((a_ for a_, b_ in reps if a_ > hi), default=None)
        s0 = lo - (min_flank if before is None else min(min_flank, lo - before))
        s1 = hi + (min_flank if after is None else min(min_flank, after - hi))
        if (s0, s1) in tested:
            continue                        # both copies inside one repeat region: one stretch
        tested.add((s0, s1))
        if s0 < 0 or s1 > len(hap):
            why.append(f"copy {lo - off + 1}-{hi - off} reaches the end of the host flank"); continue
        need = s1 - s0
        if need > longest:
            why.append(f"{need} bp to span, longer than any read ({longest})"); continue
        stretch = hap[s0:s1]
        reads = recruit_matching(pool, stretch, min_identity=min_identity) if hasattr(pool, "recruit") else dict(pool)
        reads = _own_only(pool, reads)      # part C: a copy number is proven by a read of this sample
        sal = mappy.Aligner(seq=stretch, preset=platform.active().map_preset)
        both = confseq.active()
        if not any(h.r_st <= slack and h.r_en >= len(stretch) - slack and (
                   confseq.stat_hit(h, s_, stretch, keep_big=True).passes(min_identity) if both else
                   h.mlen / max(h.blen, 1) >= min_identity)
                   for rid_, s_ in reads.items() for h in sal.map(s_)):
            why.append(f"no read spans the {need} bp")
    if not why:
        note = collapsed()
        return None if note is None else (note, (0, 0), (len(allele), len(allele)))
    note = (f"the allele ({len(allele)} bp) holds a copy of itself, {x1[0] + 1}-{x1[1]} ~ {x2[0] + 1}-{x2[1]} "
            f"({ident:.3f} over {x2[1] - x2[0]} bp), and no read proves the number of copies "
            f"({'; '.join(why)}): the join may have gone round a circle, through a variant of the element or across "
            f"a tandem array")
    return note, x1, x2


REENTRY_SLACK = 300      # bases: a walk entering the host this close to a breakpoint re-enters AT it (a landing)
WALK_OFF_COVER = 0.9     # share of the walk's tip a host chain must hold for the walk to have walked off
MARGIN = 200             # bases: the chain reaches the tip end within this, consecutive blocks are collinear within it
COPY_ID = 0.95           # a chain below this identity is a divergent relative's version of the host (M17): no far anchor


def walk_off(ext: str, side: str, ref, contig: Optional[str], tip_len: int = 5000, min_block: int = 2000,
             margin: int = MARGIN) -> Optional[tuple]:
    """Has the walk left the insert and walked into the host? (haplotype first, 2026-10-05.)

    Until then the whole extension was scanned every round and the EARLIEST host block anywhere in it stopped the
    walk (`scan_reference`, round 24's M17). An insert can carry a block of its own host ([novel][IS][block][novel]:
    the host-block set's H2 / H3, arena A5, 2077_C 192970), and such a walk was cut at the block it should walk
    through. A walk has walked off when its TIP is host: a chain of placed host blocks of this contig (asm20, no
    identity ceiling, so a divergent relative's chromosome counts, M17), collinear within `margin`, reaching within
    `margin` of the tip end and covering >= WALK_OFF_COVER of the last `tip_len` bases. A walk shorter than
    `tip_len` never walks off; an embedded host block is walked through because the reads go on past it into
    material that is not host. Returns (novel_len, contig, pos, far_anchor, strand) or None: `novel_len` = the walk's
    bases before the chain (R) / after it (L, reference orientation), `pos` = the first host base entered (R) / the
    last one before the walk's material (L), `far_anchor` = (contig, r_st, r_en, '+' | '-') of the chain, None when the
    chain is a divergent relative's (it names no position of this genome), `strand` = '+' | '-', the chain's strand.

    Only a '+' walk-off is a RE-ENTRY (ladder D1, 2026-10-09): the walk continues the reference in its own orientation
    past `pos`, the geometry of a pair walk's landing (a placed block on strand + beginning / ending at the partner).
    A '-' walk-off reads the host backwards from `pos`: the walk's material ends at an inversion junction (at an
    inversion the clip tail IS the inverted segment, and the walk walks off after 0 bp). It stops the side and keeps
    its far anchor (strand '-', the inversion machinery's evidence), but it names no re-entry position: no landing at
    a partner, no `reentry_at`, so neither part B's pairing nor a self re-entry can read it as a replacement /
    deletion / insertion junction.

    `contig` None (2026-11-15, finddel/seedwalk.py): the walk has no contig of its own (it started from a seed, not
    from a breakpoint), and a chain on ANY contig of the reference is where it has arrived. A chain is still one
    contig's (`collinear`). `extend_insertion` always names its contig, so nothing changes for a breakpoint walk."""
    if ref is None or len(ext) < tip_len:
        return None
    n = len(ext)
    blocks = sorted(ref.host_blocks(ext, contig, min_block=min_block), key=lambda b: b[0])
    if not blocks:
        return None

    def collinear(x, y):                       # x before y on the query
        if x[2] != y[2] or x[5] != y[5]:
            return False
        qgap = y[0] - x[1]
        rgap = (y[3] - x[4] - 1) if x[5] == 1 else (x[3] - y[4] - 1)
        return -margin <= qgap <= margin and -margin <= rgap <= margin and abs(qgap - rgap) <= margin

    if side == "R":
        last = max(blocks, key=lambda b: b[1])
        if n - last[1] > margin:
            return None
        chain = [last]
        for b in sorted((b for b in blocks if b is not last), key=lambda b: -b[1]):
            if collinear(b, chain[0]):
                chain.insert(0, b)
        tip_lo, tip_hi = n - tip_len, n
    else:
        last = min(blocks, key=lambda b: b[0])
        if last[0] > margin:
            return None
        chain = [last]
        for b in sorted((b for b in blocks if b is not last), key=lambda b: b[0]):
            if collinear(chain[-1], b):
                chain.append(b)
        tip_lo, tip_hi = 0, tip_len
    covered, cur = 0, tip_lo
    for b in sorted(chain, key=lambda b: b[0]):
        a_, e_ = max(b[0], cur), min(b[1], tip_hi)
        if e_ > a_:
            covered += e_ - a_
            cur = e_
    if covered < WALK_OFF_COVER * tip_len:
        return None
    ctg, strand = chain[0][2], chain[0][5]
    if side == "R":
        first = chain[0]
        novel, pos = first[0], (first[3] if strand == 1 else first[4])
    else:
        first = chain[-1]
        novel, pos = n - first[1], (first[4] if strand == 1 else first[3])
    divergent = any(b[6] < COPY_ID for b in chain)
    far = None if divergent else (ctg, min(b[3] for b in chain), max(b[4] for b in chain), "+" if strand == 1 else "-")
    return novel, ctg, pos, far, "+" if strand == 1 else "-"


def contested_entry(material: str, side: str, contig: str, pos: int, strand: str, pool, ref, flank_host: str = "",
                    min_identity: float = 0.99, slack: int = REENTRY_SLACK, min_cont: int = 500, edge: int = 50,
                    min_flank: int = 200, any_contig: bool = False) -> Optional[str]:
    """Review M2 (2026-10-09): does a walk-off name its host position, or only the read the walk happened to choose?

    The walk crosses its material by single-read overlaps. When the material's end is also another locus's (one
    element inserted at two sites, an IS family, a sequence longer than the reads), the reads offered at that end
    continue into the host at more than one place, and which one the walk took is `_choose`'s order, not evidence.
    Two one-sided walks of two insertions of one element, each continuing into the OTHER site's host, named each
    other's junction and closed as reentry_both: a 60 kb replacement from two clips and no read crossing from either
    flank to the other (the M72 / M77 shape; the old pairing had no such case because nothing named a partner).
    The entry at `pos` stands unless a read holding the walk's end (`material` with the junction's `flank_host` in
    front, R; behind, L; >= min_identity to the end of the material) continues >= `min_cont` bp into a placed,
    non-repeat host block of `contig` that is not this entry (another position or strand); then it stands only when
    a read holding the WHOLE walk - >= `min_flank` bases of the junction's flank, all of the material - enters the
    host at `pos`: one molecule from the junction to the entry, the read evidence the walk's overlaps cannot give.
    Returns None (the entry stands) or the reason. Every read of the pool counts, own and foreign (closure evidence,
    decision 3). `any_contig` (M180's far re-entry, 2026-11-04): a continuation into ANOTHER contig of --ref contests
    the entry too (a relative genome assembled as its own contig, repeat_arena rel12 519128: the walk's material is an
    element the relatives carry, their reads continue from its end into the relative's host, and the walk had taken
    the host's reads into 697421, 178 kb away); the landing test of a pair walk keeps the same-contig geometry."""
    if ref is None or not material or len(material) < 200:
        return None
    ctx = (flank_host + material) if side == "R" else (material + flank_host)
    probe = ctx[-1000:] if side == "R" else ctx[:1000]
    reads = recruit_matching(pool, probe, min_identity=min_identity) if hasattr(pool, "recruit") else dict(pool)
    if not reads:
        return None
    al = mappy.Aligner(seq=ctx, preset=platform.active().map_preset)
    nf, nm = len(flank_host), len(material)
    hold = min(min_flank, nf)

    def entry(cont: str):
        best = None
        for h in ref.idx.map(cont):
            if (h.ctg != contig and not any_contig) or h.mapq < ref._mq(None) or h.mlen / max(h.blen, 1) < 0.95:
                continue
            if (side == "R" and h.q_st > edge) or (side == "L" and h.q_en < len(cont) - edge):
                continue
            if ref._block_is_repeat(h.ctg, h.r_st, h.r_en):
                continue                    # a continuation into a repeat copy names no host position
            if best is None or h.mlen > best.mlen:
                best = h
        if best is None:
            return None
        if side == "R":
            return (best.r_st + 1 if best.strand == 1 else best.r_en), best.strand, best.ctg
        return (best.r_en if best.strand == 1 else best.r_st + 1), best.strand, best.ctg
    want = 1 if strand == "+" else -1
    agree_whole, other = False, {}
    for rid, s_ in reads.items():
        for h in al.map(s_):
            if h.mlen / max(h.blen, 1) < min_identity:
                continue
            q = s_ if h.strand == 1 else revcomp(s_)
            qs, qe = (h.q_st, h.q_en) if h.strand == 1 else (len(s_) - h.q_en, len(s_) - h.q_st)
            if side == "R":
                if h.r_en < len(ctx) - edge:
                    continue
                cont = q[qe + (len(ctx) - h.r_en):][:2000]
                whole = h.r_st <= nf - hold
            else:
                if h.r_st > edge:
                    continue
                c0 = qs - h.r_st
                cont = q[max(0, c0 - 2000):max(0, c0)]
                whole = h.r_en >= nm + hold
            if len(cont) < min_cont:
                continue
            e = entry(cont)
            if e is None:
                continue
            if e[1] == want and abs(e[0] - pos) <= slack and (not any_contig or e[2] == contig):
                agree_whole = agree_whole or whole
            else:
                other[e] = other.get(e, 0) + 1
            break
    if not other or agree_whole:
        return None
    alt = ", ".join(f"{(c_ + ':') if c_ != contig else ''}{p_}{'+' if st_ == 1 else '-'} ({n} read{'s' if n > 1 else ''})"
                    for (p_, st_, c_), n in sorted(other.items(), key=lambda t: -t[1])[:3])
    return (f"walk-off contested: the walk enters the host at {pos}, but reads holding its last bases continue into "
            f"the host at {alt}, and no read holding the whole walk from its junction's flank enters at {pos}: "
            f"the material is shared by more than one locus and the walk's read choice names none")


def _side_status(stopped: dict) -> str:
    """Status of a two-sided extension where each side may have stopped for its own reason."""
    parts = [f"{v}({k})" for k, v in stopped.items() if v]
    if len(parts) == 2 and stopped["R"] == stopped["L"]:
        return stopped["R"]
    return "+".join(parts) if parts else "no_growth"


def _round(seed: str, cand: dict, min_overlap: int, min_identity: float, min_ext: int, tip_slack: int, tip_len: int,
           depth: Optional[int], depth_ratio: float, anchor: Optional[str] = None, brake_tip: Optional[int] = None,
           own=None, agree: bool = False, last: Optional[tuple] = None):
    """One side, one round. Returns (chosen Overhang or None, stop status or None, n_brake, overhang list).
    `anchor`: reference flank put in front of the seed while a repeat seed is unanchored (round 14); the seed the
    caller keeps is flank-free, the overhangs are measured from the same seed end either way. `n_brake` is the
    number of reads covering the brake window (round 14 (c): with reads shorter than the tip the whole-tip count
    was 0 from round 4 on at susan 2256_C, so the brake could never fire; the window is min(tip_len, a read-length
    quantile of the pool), a quantity the reads can supply). `own(read_id)`: whether a read may count (part C: the
    brake counts this sample's reads only; its premise "more reads over the tip than this molecule's own depth" is a
    statement about one sample, and another sample's reads over the tip are what made them recruitable at all). A
    foreign read is still a candidate extension. None = every read counts. `agree` (round 28, item 2, low-frequency
    sites): the chosen read's overhang must agree with the other reads' overhangs (`_choose_agreeing`). `last` = (donor read id, the seed
    length before the donor's overhang was appended) of the side's last growth, None in round 1: a round without any
    overhang then asks `_private_tip` (platform profile `ragged_ends`) whether the walk's tip is the donor's private end;
    if so the walk is cut (`Overhang.cut` bases from its end) and the round goes on with the reads that leave it."""
    full = (anchor + seed) if anchor else seed
    ov = _overhangs(full, cand, min_overlap, min_identity, min_ext, tip_slack, tip_len,
                    anchor_len=len(anchor) if anchor else 0, brake_tip=brake_tip)
    if not ov and last is not None and platform.active().ragged_ends:
        got = _private_tip(full, cand, last[0], last[1] + len(anchor or ""), min_overlap, min_identity, min_ext, tip_slack,
                           tip_len, len(anchor) if anchor else 0, brake_tip)
        if got:
            ov = got[1]
    if not ov:
        return None, None, 0, []
    n_brake = sum(1 for o in ov if o.brake_hit and (own is None or own(o.read_id)))
    if depth_ratio and depth is not None and n_brake > depth_ratio * max(depth, 1):
        return None, "shared_sequence", n_brake, ov
    return (_choose_agreeing(ov, min_identity) if agree else _choose(ov)), None, n_brake, ov


def repeat_seed_anchor(ref, contig: Optional[str], pos: Optional[int], seed: str, side: str, flank: int = 2000) -> Optional[str]:
    """Round 14 (a): the reference flank a REPEAT seed must be anchored in before it walks, or None for a unique
    seed. A seed lying wholly inside a block the contig carries more than once (`RefIndex.seq_is_repeat`) names
    no position: recruiting reads by that seed alone recruits every copy's reads, and the walk assembles whichever
    molecule those reads come from (susan 2256_C: a 47 kb "insert" seeded by two inverted copies of a 2.4 kb
    element, closed inside a foreign molecule carrying the same element at both ends). With the flank in front
    (R: the `flank` bases before `pos`; L: the bases from `pos` on, appended after the seed in reference
    orientation, i.e. in front of it in the walk's orientation) only a read spanning flank + element - the
    carrier's own junction, the one `carrier_depth` counts - can extend the seed, until the walk holds
    `min_flank` bases beyond the element; then the normal rule resumes."""
    if ref is None or contig is None or pos is None or not seed or not ref.seq_is_repeat(seed, contig):
        return None
    fl = ref._seq(contig, max(0, pos - flank), pos) if side == "R" else ref._seq(contig, pos - 1, pos - 1 + flank)
    return fl or None


def _record(recruited: dict, ov: list, chosen, side: str, rnd: int) -> None:
    """Remember every read that qualified this round (a read is kept under its first round; chosen wins)."""
    for o in ov:
        prev = recruited.get(o.read_id)
        is_chosen = chosen is not None and o.read_id == chosen.read_id
        if prev is None or (is_chosen and not prev["chosen"]):
            recruited[o.read_id] = dict(side=side, round=rnd, identity=round(o.identity, 5), match_len=o.match_len,
                                        full_tip=int(o.full_tip), chosen=int(is_chosen))


def extend_insertion(seed_r: str, seed_l: str, pool, min_overlap: int = 1000, min_identity: float = 0.99,
                     min_ext: int = 200, tip_slack: int = 50, tip_len: int = 5000, max_rounds: int = 50,
                     max_len: int = 200000, bridge_min_overlap: int = 300, site_reads: Optional[dict] = None,
                     max_hits: Optional[int] = None, ref=None, contig: Optional[str] = None,
                     a_pos: Optional[int] = None, b_pos: Optional[int] = None, depth_ratio: float = 5.0,
                     l_junction: Optional[int] = None, core: str = "", reentry_slack: int = REENTRY_SLACK, walk_min_block: int = 2000,
                     carrier: Optional[dict] = None, min_flank: int = 500, brake_quantile: float = 0.25,
                     one_sided: Optional[str] = None, closure_min: int = 2, consensus_af: float = 0.30,
                     **_ignored) -> ExtendResult:
    """pool: a finddel.pool.ReadPool (reads recruited by the seed tip through the minimizer index) or a plain dict
    read_id -> sequence (every read is aligned each round; unit tests). site_reads: the site's own clipped tails,
    always considered. carrier: precomputed {"R": depth, "L": depth}; otherwise measured here when ref/contig/
    positions are given. l_junction: the base before the L reads re-enter the reference (default b_pos); it lies
    |O| bp before b_pos when a direct repeat O flanks the insertion (an att core / target-site duplication, M55)
    and is what the L-side tests (carrier probe, repeat-seed anchor, host flank) start from. See the module
    docstring for the rule and the stops.

    one_sided ("R" | "L", 2026-10-09, shuai): the single walk of a one-sided breakpoint (CLIP_R_ONLY / CLIP_L_ONLY).
    There is no partner: the other seed is empty and that side is `absent`, no bridge is tried, no landing at a
    partner breakpoint and no re-entry closure exist. The guards are the pair walk's own: walk_off (a walk-off
    names its host position in `reentry_at`, for the pairing pass in cmd_extend), the high-copy brake, the repeat-
    seed anchor, no_growth, max_rounds, max_len (on the single seed). A one-sided walk never closes by itself; its
    `lower_bound` is the walked tail."""
    if one_sided not in (None, "R", "L"):
        raise ValueError(f"one_sided must be None, 'R' or 'L', not {one_sided!r}")
    if one_sided == "R":
        seed_l = ""
    elif one_sided == "L":
        seed_r = ""
    res = ExtendResult(seed_r, seed_l, 0, None)
    res.one_sided = one_sided
    lj = l_junction if l_junction is not None else b_pos
    # the R walk's partner breakpoint: where the L reads re-enter (an att core puts it |O| bp before b_pos); b_pos
    # itself for every row without a core (lj = b_pos there)
    r_partner = lj + 1 if lj is not None and b_pos is not None and lj < b_pos else b_pos
    # the host flanks around the insertion, for the copy-number proof of a closed allele (M57)
    fl_host = (ref.idx.seq(contig, max(0, a_pos - 2000), a_pos) or "") if ref is not None and contig and a_pos is not None else ""
    fr_host = (ref.idx.seq(contig, lj - 1, lj - 1 + 2000) or "") if ref is not None and contig and lj is not None else ""

    def _unproven_copy(seq: str, l_start: int) -> bool:
        """M57 (2026-09-26): a closed allele that holds a copy of itself no read proves is no closure
        (`unproven_self_copy`). The walks stop; each is cut where it enters the copy it has already walked (the R walk
        at the second copy's start, the L walk, which begins at `l_start` in allele coordinates, at the first copy's
        end), and the site is a LOWER_BOUND of the shorter cut walk (round 14's rule, `lower_bound`)."""
        sc = unproven_self_copy(seq, pool, fl_host, fr_host, min_identity=min_identity)
        if sc is None:
            return False
        note, (a1, b1), (a2, b2) = sc
        if len(res.seed_r) > a2:
            res.seed_r = res.seed_r[:a2]
        if b1 > l_start:
            res.seed_l = res.seed_l[b1 - l_start:]
        res.refused.append(("self_copy", "", note))
        res.status = "self_copy"
        return True

    br = None if one_sided else bridge_tails({"R": seed_r}, {"L": seed_l}, min_overlap=bridge_min_overlap,
                                             min_identity=min_identity, flank_l=fl_host or None, flank_r=fr_host or None)
    if br and not ((ref is not None and contig is not None and ref.seq_is_shared(br.overlap_seq))
                   or overlap_is_shared(pool, br.seq, br.r_start, br.r_start + br.overlap, fl_host, fr_host)):
        if _unproven_copy(br.seq, br.r_start):
            return res
        res.bridged = br; res.status = "bridged"
        return res
    if br:
        res.refused_overlaps.append((0, br.overlap, br.size, len(seed_r) + len(seed_l), "inside a repeat copy"))
    indexed = hasattr(pool, "recruit")
    own_ = getattr(pool, "own", None)          # part C: who may count in the brake (None = every read)
    site_reads = site_reads or {}
    used_r, used_l = set(), set()
    n_site = len(site_reads)
    if carrier is None:
        carrier = {"R": carrier_depth(pool, ref, contig, a_pos, seed_r, "R", min_identity=min_identity) if one_sided != "L" else None,
                   "L": carrier_depth(pool, ref, contig, lj, seed_l, "L", min_identity=min_identity) if one_sided != "R" else None}
    # the measured value is used as is: the site's clipped reads are NOT a lower bound, because they may be
    # secondary alignments or tails too short to span the junction (94_C:912102 had 10 site tails but a single
    # read in the whole pool spanning flank + insertion); the site count only stands in when nothing was measured
    depth = {k: (v if v is not None else (n_site or None)) for k, v in carrier.items()}
    # M56 (2026-10-04): the brake's premise is "more reads over the tip than this molecule's depth = other genomes
    # share the sequence"; the molecule's depth is every copy of THIS element in the sample - the integrated carriers
    # AND its free circles (an induced prophage at cn x the host depth: 44-141 reads over each tip against a cap of
    # 5 x 5-20 carriers stopped both walks in round 1). The circle copies are counted at the END -> core -> START
    # junction only they carry (element_circle_depth) and added to each side's carrier depth; nothing else changes.
    # (a one-sided walk has no element end to test: the circle junction needs both of its ends)
    res.circle_depth = element_circle_depth(pool, seed_r, seed_l, core, min_identity=min_identity) if indexed and not one_sided else None
    if res.circle_depth:
        depth = {k: (v or 0) + res.circle_depth for k, v in depth.items()}
    res.carrier_depth = depth
    # round 28, item 2 (M161): a site's frequency as the pool sees it decides how each round's read is chosen: at a
    # low-frequency site the chosen read's own errors are the walk's sequence, so the chosen overhang must agree with
    # the other qualifying overhangs (`_choose_agreeing`) and the final ALT is voted without the reads placed better
    # elsewhere in --ref (`polish_assembled(ref=)`); at a frequent site the chosen read is one of many agreeing reads
    # and the walk stays as written (byte-identical). A per-round vote over each appended stretch was measured and
    # removed: on 172 INS / REP truth events it moved no ALT toward the truth and one away (stress_circle 21410).
    res.freq_est = site_frequency(pool, ref, contig, a_pos, lj, carrier, min_identity=min_identity)
    low = bool(consensus_af) and res.freq_est is not None and res.freq_est < consensus_af

    def candidates(seed: str, used: set) -> dict:
        if indexed:
            ids = [rid for rid, _ in pool.recruit(seed[-tip_len:], min_match=min(min_overlap, len(seed)),
                                                  max_hits=max_hits, exclude=used)]
            cand = pool.get(ids)
        else:
            cand = {k: v for k, v in pool.items() if k not in used}
        cand.update({k: v for k, v in site_reads.items() if k not in used})
        return cand

    last = {"R": None, "L": None}       # side -> (donor read id, walk length before its overhang was appended): `_private_tip`

    def _cut_tip(side: str, rnd: int, ext, donor, walk: str) -> None:
        """Record that `side`'s walk dropped the last `ext.cut` bases (the donor's private end) in round `rnd`."""
        res.cut_tips.append((rnd, side, donor[0], ext.cut, len(walk) - ext.cut, ext.read_id, str(walk[len(walk) - ext.cut:])))
    stopped = {"R": None, "L": None}
    if one_sided:
        stopped["L" if one_sided == "R" else "R"] = "absent"

    def _status() -> str:
        if one_sided:
            return stopped[one_sided] or "no_growth"
        return _side_status(stopped)
    # round 14 (a): a repeat seed walks only once anchored in its reference flank; (c): the brake window
    seed0 = {"R": len(res.seed_r), "L": len(res.seed_l)}
    res.anchored = {"R": repeat_seed_anchor(ref, contig, a_pos, res.seed_r, "R"),
                    "L": repeat_seed_anchor(ref, contig, lj, res.seed_l, "L")}
    res.anchored = {k: v for k, v in res.anchored.items() if v}
    brake_tip = _brake_tip(pool, tip_len, brake_quantile)

    def _anchor(side: str) -> Optional[str]:
        fl = res.anchored.get(side)
        if not fl:
            return None
        grown = (len(res.seed_r) if side == "R" else len(res.seed_l)) - seed0[side]
        if grown >= min_flank:
            return None                     # the walk holds unique sequence beyond the element: normal rule
        return fl if side == "R" else revcomp(fl)

    brake_refused_since = {}

    def _overlap_ok(br) -> bool:
        """Round 14 (b): an overlap lying inside a block the contig carries more than once joins two walks at a
        repeat copy, not at a junction (susan 2256_C, 2678_C REP_63 / REP_82): refused, both sides keep walking.
        M145: "more than once" is read from the pool (`pool.overlap_is_shared`, 2026-11-04: reads carrying the
        overlap between other sequences than the walks' own, i.e. another copy of the element wherever it is;
        before, the whole --ref's copy count): an element with copies only in other genomes makes the overlap
        ambiguous all the same.
        An overlap with a walk the brake has stopped runs through that walk's tip, where the reads cannot say by
        themselves whose copy either walk is on: it is a meeting only when the reads prove it (round 28, item 3; the
        module docstring): the stopped side's junction has >= closure_min host carriers and >= closure_min reads of
        this genome cross the meeting window. Else refused; the other walk goes on (a landing is judged by
        `_reentry`) and the shorter walk is the bound."""
        if br is None:
            return True
        if (ref is not None and contig is not None and ref.seq_is_shared(br.overlap_seq)) or \
                overlap_is_shared(pool, br.seq, br.r_start, br.r_start + br.overlap, fl_host, fr_host):
            res.refused_overlaps.append((res.rounds, br.overlap, br.size, len(res.seed_r) + len(res.seed_l), "inside a repeat copy"))
            return False
        braked_sides = [side for side in ("R", "L") if side in res.braked]
        if not braked_sides:
            return True
        # round 28, item 3: the brake stopped the walk; whether the walks met is decided by reads. The stopped side's
        # junction must be this contig's (>= closure_min host carriers, M146's placement) and >= closure_min reads of
        # this genome must cross the meeting window of the joined allele (`meeting_evidence`); else no meeting.
        carriers = min((carrier.get(side) or 0) for side in braked_sides)
        n_here, n_all = (meeting_evidence(br.seq, (br.r_start, br.r_start + br.overlap), pool, fl_host, fr_host, ref=ref,
                                          min_identity=min_identity) if carriers >= closure_min else (0, 0))
        if carriers >= closure_min and n_here >= closure_min:
            sides = "+".join(braked_sides)
            res.closure_reads = n_here
            res.brake_note = (f"overlap of {br.overlap} bp runs through the {sides} walk's brake-stopped tip: a meeting, "
                              f"{n_here} reads of this genome cross it ({n_all} in all), {carriers} host carriers at the stopped junction")
            res.refused = [x for x in res.refused if x[0] != "bridge"]
            return True
        for side in braked_sides:
            window, n, cap = res.braked[side]
            # the other walk keeps growing and the same overlap comes back longer every round: one note per
            # braked side, carrying the latest overlap and the round the refusals began
            since = brake_refused_since.setdefault(side, res.rounds)
            rounds = f"round {since}" if since == res.rounds else f"rounds {since}-{res.rounds}"
            why = (f"{carrier.get(side) or 0} host carriers at the stopped junction, below {closure_min}" if carriers < closure_min
                   else f"{n_here} reads of this genome cross the meeting ({n_all} in all), below {closure_min}")
            res.refused = [x for x in res.refused if x[:2] != ("bridge", side)]
            res.refused.append(("bridge", side, f"overlap of {br.overlap} bp ({rounds}) runs through the {side} walk's "
                                f"brake-stopped tip ({n} reads over {window} bp, cap {cap:g}): no meeting ({why})"))
        return False

    def _reentry(side: str, closed: str) -> bool:
        """A walk of `side` landed at the partner breakpoint with `closed` as the insertion. Round 14 (shuai,
        2026-09-22: "佐证必须到达闭合点"): the corroboration must REACH the closure. The walk is frozen at the landing
        (as at `enters_reference`) and the site closes only when the other walk lands at ITS partner breakpoint
        as well and the two closed sequences agree end to end (`walk_agrees` both ways): `reentry_both`. Fitting
        tails of the other side and a walk that agrees over what it covers are written into the note, not a
        closure (susan 3589_C: 9.8 kb of agreement and two fitting tails corroborated nothing about the 75 kb
        beyond). A landed walk is not bridged by overlap either: the other walk's overlap with a sequence that
        already spans the insert is the same agreement, not a meeting. Until the other walk lands the row is a
        LOWER_BOUND (`lower_bound`: the shorter walk, which holds whether or not the landed walk is right)."""
        other = "L" if side == "R" else "R"
        walk = res.seed_l if side == "R" else res.seed_r
        fit = [k.split(":", 1)[1] for k, t in site_reads.items()
               if k.startswith(f"tail{other}:") and _tail_matches(t, closed, other)]
        if side == "R":
            res.seed_r = closed
        else:
            res.seed_l = closed
        res.landed[side] = closed
        stopped[side] = "landed"
        if other in res.landed:
            cr, cl = (closed, res.landed[other]) if side == "R" else (res.landed[other], closed)
            ok1, why1 = walk_agrees(cr, cl, "L", min_identity=min_identity)
            ok2, why2 = walk_agrees(cl, cr, "R", min_identity=min_identity)
            if ok1 and ok2:
                res.refused = [x for x in res.refused if x[0] != other]     # the first landing's note is superseded
                res.seed_r, res.seed_l = cr, cl
                if _unproven_copy(cr, 0):          # M57: both walks hold the element twice; the L walk spans cr too
                    return True
                fit_r = [k.split(":", 1)[1] for k, t in site_reads.items() if k.startswith("tailR:") and _tail_matches(t, cr, "R")]
                fit_l = [k.split(":", 1)[1] for k, t in site_reads.items() if k.startswith("tailL:") and _tail_matches(t, cr, "L")]
                res.status = "reentry_both"; res.reentry_seq = cr; res.reentry_side = "both"
                res.reentry_support = list(dict.fromkeys(fit_r + fit_l))
                res.reentry_note = (f"both walks re-enter at their partner breakpoints and agree ({why1}; "
                                    f"{len(fit_r)} R and {len(fit_l)} L tails fit)")
                return True
            res.refused.append((side, len(closed), f"both walks re-enter at their partner breakpoints but disagree: "
                                                    f"{why1 if not ok1 else why2}"))
            return False
        ok, why = walk_agrees(closed, walk, other, min_identity=min_identity)
        res.refused.append((side, len(closed), f"{side} walk re-enters at the partner breakpoint after {len(closed)} bp; "
                                                f"{len(fit)} {other} tail{'s' if len(fit) != 1 else ''} fit; {why}; "
                                                f"a closure needs the {other} walk to re-enter as well"))
        return False

    for rnd in range(1, max_rounds + 1):
        grew = False
        braked_now = set()          # the sides the high-copy brake stopped THIS round (M159: their tip is tested once)
        if stopped["R"] is None:
            anc = _anchor("R")
            cand = candidates((anc or "") + res.seed_r, used_r)
            ext, st, n_full, ov = _round(res.seed_r, cand, min_overlap, min_identity, min_ext, tip_slack, tip_len,
                                         depth["R"], depth_ratio, anchor=anc, brake_tip=brake_tip, own=own_, agree=low,
                                         last=last["R"])
            n_ov = len(ov); _record(res.recruited, ov, ext, "R", rnd)
            if st:
                stopped["R"] = st; res.log.append((rnd, "R", 0, n_full, len(cand), n_ov))
                if st == "shared_sequence":
                    res.braked["R"] = (brake_tip or tip_len, n_full, depth_ratio * max(depth["R"] or 1, 1))
                    braked_now.add("R")
            elif ext:
                if ext.cut:
                    _cut_tip("R", rnd, ext, last["R"], res.seed_r)
                    res.seed_r = res.seed_r[:len(res.seed_r) - ext.cut]
                last["R"] = (ext.read_id, len(res.seed_r))
                res.seed_r += ext.seq; used_r.add(ext.read_id); grew = True
                res.log.append((rnd, "R", len(ext.seq), n_full, len(cand), n_ov, round(ext.identity, 5)))
            else:
                stopped["R"] = "repeat_seed_unanchored" if anc else "no_growth"
        if stopped["L"] is None:
            anc = _anchor("L")
            rc_seed = revcomp(res.seed_l)
            cand = candidates((anc or "") + rc_seed, used_l)
            rc_pool = {k: revcomp(v) for k, v in cand.items()}
            ext, st, n_full, ov = _round(rc_seed, rc_pool, min_overlap, min_identity, min_ext, tip_slack, tip_len,
                                         depth["L"], depth_ratio, anchor=anc, brake_tip=brake_tip, own=own_, agree=low,
                                         last=last["L"])
            n_ov = len(ov); _record(res.recruited, ov, ext, "L", rnd)
            if st:
                stopped["L"] = st; res.log.append((rnd, "L", 0, n_full, len(cand), n_ov))
                if st == "shared_sequence":
                    res.braked["L"] = (brake_tip or tip_len, n_full, depth_ratio * max(depth["L"] or 1, 1))
                    braked_now.add("L")
            elif ext:
                if ext.cut:
                    _cut_tip("L", rnd, ext, last["L"], rc_seed)
                    rc_seed = rc_seed[:len(rc_seed) - ext.cut]
                last["L"] = (ext.read_id, len(rc_seed))
                grown = rc_seed + ext.seq
                res.seed_l = revcomp(grown); used_l.add(ext.read_id); grew = True
                res.log.append((rnd, "L", len(ext.seq), n_full, len(cand), n_ov, round(ext.identity, 5)))
            else:
                stopped["L"] = "repeat_seed_unanchored" if anc else "no_growth"
        res.rounds = rnd
        res.used = used_r | used_l
        # a landed walk already spans the insert: the other walk overlapping it is agreement, not a meeting (`_reentry`)
        br = None if res.landed or one_sided else bridge_tails({"R": res.seed_r}, {"L": res.seed_l}, flank_l=fl_host or None, flank_r=fr_host or None, min_overlap=bridge_min_overlap, min_identity=min_identity)
        if br and _overlap_ok(br):
            if not _unproven_copy(br.seq, br.r_start):
                res.bridged = br; res.status = "bridged"
            return res
        if ref is not None and contig is not None:
            # (a) walk-off (haplotype first, 2026-10-05): a side whose TIP has become host stops, cut where its
            # material ends, and keeps the host it walked into as its far anchor; a host block inside the insert is
            # walked through (`walk_off`; before, the earliest host block anywhere in the walk stopped it, M17's
            # whole-extension scan). A walk-off AT the partner breakpoint is a landing (round 14's `_reentry`).
            for side, seed in (("R", res.seed_r), ("L", res.seed_l)):
                braked_here = side in braked_now
                if stopped[side] is not None and not braked_here:
                    continue        # a stopped side (landed walk, walk-off, an earlier brake) is frozen: nothing new to test
                # a landing: a placed host block of the walk that BEGINS at the partner breakpoint (R) / ENDS there (L)
                # is the closure whatever the tip holds (prophage_s1 750566: an IS insertion's L walk entered the host
                # at the partner, the brake stopped it before a tip length of host was walked, and the site that the
                # whole-extension scan had closed in round 2 became a one-sided BND)
                land = None
                for b in ref.host_blocks(seed, contig, min_block=walk_min_block) if len(seed) > walk_min_block and not one_sided and not braked_here else []:
                    if b[5] != 1:
                        continue
                    if side == "R" and r_partner is not None and abs(b[3] - r_partner) <= reentry_slack:
                        land = b[0] if land is None else min(land, b[0])
                    if side == "L" and a_pos is not None and abs(b[4] - a_pos) <= reentry_slack:
                        land = len(seed) - b[1] if land is None else min(land, len(seed) - b[1])
                if land is not None:
                    if _reentry(side, res.seed_r[:land] if side == "R" else res.seed_l[len(res.seed_l) - land:]):
                        return res
                    continue
                # M159 (2026-10-10, stress_hostblock s3 710290): the brake's verdict is about the window it measured
                # ("more reads over these bases than this molecule's own depth"), and a walk that has entered the host
                # trips it there before a `tip_len` of host is walked (72x of host reads against 3-5 carriers), after
                # which a frozen side was never tested again: a one-sided walk kept 3.5 kb of host in its tail and the
                # M95 bridge of the two one-sided tails of one insertion failed (a 320 kb false DEL). A host chain over
                # the brake's own window is a walk-off at that chain: the walk is cut to its material, the host it
                # entered is its far anchor, and the brake's record goes (its verdict named the host, the cut removed it)
                win = min(tip_len, res.braked[side][0]) if braked_here else tip_len
                hit = walk_off(seed, side, ref, contig, tip_len=win, min_block=walk_min_block)
                if hit is None:
                    continue
                novel, ctg, pos, far, strand = hit
                # ladder D1: only a walk-off on the plus strand re-enters (continues the reference past `pos`, the
                # landing test's geometry above); a minus-strand walk-off is an inversion junction, never a landing
                at_partner = not one_sided and strand == "+" and (
                    (side == "R" and r_partner is not None and abs(pos - r_partner) <= reentry_slack)
                    or (side == "L" and a_pos is not None and abs(pos - a_pos) <= reentry_slack))
                if at_partner:
                    if _reentry(side, res.seed_r[:novel] if side == "R" else res.seed_l[len(res.seed_l) - novel:]):
                        return res
                    continue
                # M17 (round 24): a walk-off stops THAT side only; the other side keeps walking and may still meet
                # the kept novel prefix. The walked-off remainder is cut: past the crossing the reads cannot say
                # whose copy of the host the walk is on.
                stopped[side] = f"enters_reference@{ctg}:{pos}"
                brake_note = ""
                if braked_here:
                    _, n_b, cap_b = res.braked.pop(side)
                    brake_note = f" (the high-copy brake stopped it over {win} bp of that host: {n_b} reads, cap {cap_b:g})"
                contest = None
                if far is not None:
                    contest = contested_entry(seed[:novel] if side == "R" else seed[len(seed) - novel:], side, ctg, pos,
                                              far[3], pool, ref, fl_host if side == "R" else fr_host,
                                              min_identity=min_identity, slack=reentry_slack)
                if contest is not None:
                    res.contested[side] = contest       # review M2: the walk names no host position
                elif far is not None:
                    res.far_anchor[side] = far
                    if strand == "+":                   # ladder D1: a '-' walk-off names no re-entry position
                        res.reentry_at[side] = (ctg, pos)
                res.refused.append((side, novel, f"{side} walk runs into reference {ctg}:{pos} after {novel} bp "
                                                 f"of novel sequence{brake_note}: that side stops"
                                                 + ("" if one_sided else ", the other goes on")))
                if side == "R":
                    res.seed_r = res.seed_r[:novel]
                else:
                    res.seed_l = res.seed_l[len(res.seed_l) - novel:]
            # (b) tip junction test: re-entry exactly at the tip AT the partner breakpoint is a landing; a re-entry
            # anywhere else is no stop by itself (the walk goes on, and `walk_off` stops it once its tip is host)
            # the R walk lands where the L reads re-enter: |O| bp before the R junction when a core flanks the insert
            r_bp = min(a_pos, lj + 1) if a_pos is not None and lj is not None else (a_pos if a_pos is not None else 0)
            hit_r = ref.reentry_right(res.seed_r, contig, r_bp) if stopped["R"] is None and not one_sided else None
            if hit_r:
                B, novel = hit_r
                if r_partner is not None and abs(B - r_partner) <= reentry_slack:
                    if _reentry("R", res.seed_r[:novel]):
                        return res
            hit_l = ref.reentry_left(res.seed_l, contig, b_pos if b_pos is not None else 10**12) if stopped["L"] is None and not one_sided else None
            if hit_l:
                A, novel = hit_l
                if a_pos is not None and abs(A - a_pos) <= reentry_slack:
                    if _reentry("L", res.seed_l[len(res.seed_l) - novel:]):
                        return res
        if stopped["R"] is not None and stopped["L"] is not None:
            # a side frozen THIS round trimmed its seed after the top-of-loop bridge ran: test the trimmed pair
            # once before returning (round 15: an INS_PAIR whose R walk crossed into the other allele's junction
            # one round before its 529 bp overlap was tested became a LOWER_BOUND of 3966 + 529 bp)
            br = None if res.landed or one_sided else bridge_tails({"R": res.seed_r}, {"L": res.seed_l}, flank_l=fl_host or None, flank_r=fr_host or None,
                                                                   min_overlap=bridge_min_overlap, min_identity=min_identity)
            if br and _overlap_ok(br) and not _unproven_copy(br.seq, br.r_start):
                res.bridged = br; res.status = "bridged"; return res
            res.status = _status(); return res
        if not grew:
            res.status = _status() if any(stopped.values()) else "no_growth"; return res
        if len(res.seed_r) + len(res.seed_l) > max_len:
            # the budget is a budget on the product: a one-sided walk whose last read carried it past max_len keeps
            # exactly max_len bases of what it walked, the ones next to its junction (2026-10-09, real panel 2678_C
            # 580431: 3,334 -> 100,349 bp, vcf_out's MAX_SEQ then dropped the tail and the BND printed no ALT)
            if one_sided == "R":
                res.seed_r = res.seed_r[:max_len]
            elif one_sided == "L":
                res.seed_l = res.seed_l[len(res.seed_l) - max_len:]
            res.status = "max_len"; return res
    if not res.status:
        res.status = "max_rounds"
    res.used = used_r | used_l
    br = None if res.landed or one_sided else bridge_tails({"R": res.seed_r}, {"L": res.seed_l}, flank_l=fl_host or None, flank_r=fr_host or None, min_overlap=bridge_min_overlap, min_identity=min_identity)
    if br and _overlap_ok(br) and not _unproven_copy(br.seq, br.r_start):
        res.bridged = br; res.status = "bridged"
    return res


def rejoin_walks(res_r: ExtendResult, res_l: ExtendResult, pool, ref=None, contig: Optional[str] = None,
                 a_pos: Optional[int] = None, l_junction: Optional[int] = None, min_identity: float = 0.99,
                 bridge_min_overlap: int = 300, junctions: Optional[tuple] = None, reentry_slack: int = REENTRY_SLACK,
                 why: Optional[list] = None, closure_min: int = 2) -> Optional[ExtendResult]:
    """The R walk of one pair and the L walk of ANOTHER pair at the same two junctions, judged as one pair by the rule
    `extend_insertion` applies to its own walks; None when they do not close.

    Big-events pairs the alleles of an insertion site by distance when no tail overlap joins them, and two alleles
    on each side at the same junction are all at distance 0: which R allele faces which L allele is a tie the
    distance cannot break, and the walks are the only evidence (mins f_40k_45k: R(45 kb) was nominated with L(40 kb)
    and R(40 kb) with L(45 kb); each pair's two walks landed at their partner breakpoints and disagreed, and both
    alleles became lower bounds although the R walk of each pair agreed end to end with the L walk of the other).
    The test is the walks' own closure rule, nothing new: both walks landed at their partner breakpoints and agree
    both ways (`walk_agrees`, round 14's reentry_both), or neither landed and they overlap outside every repeat copy
    (`bridge_tails`, round 14 (b)), an overlap through a brake-stopped tip being a meeting only when the stopped
    side's junction has >= closure_min host carriers and >= closure_min reads of this genome cross the meeting window
    (round 28, item 3, `meeting_evidence`); either way the joined allele holds no copy of itself that no read proves
    (M57).

    The walks of one-sided breakpoints (part B, 2026-10-09) are judged by the same rule: `res_r` / `res_l` may be
    one-sided results (`side_view`), and `junctions` = (A, B), the R walk's last aligned base and the L walk's first
    aligned base, puts the host flanks exactly at the two junctions (M34's flank dangles) and replaces the landing
    test, which a one-sided walk never makes (it has no partner): two walks that walked off into the host each at
    the OTHER's junction (`reentry_at`, within `reentry_slack`) have both re-entered at their partner breakpoints and
    close as reentry_both when they agree both ways. One walk naming the other's junction closes nothing by itself.
    `why`: a list the refusal reason is appended to."""
    def _no(reason: str):
        if why is not None:
            why.append(reason)
        return None
    lj = l_junction
    if junctions is not None and ref is not None and contig:
        A, B = junctions
        fl_host = ref.idx.seq(contig, max(0, A - 2000), A) or ""
        fr_host = ref.idx.seq(contig, B - 1, B - 1 + 2000) or ""
    else:
        fl_host = (ref.idx.seq(contig, max(0, a_pos - 2000), a_pos) or "") if ref is not None and contig and a_pos is not None else ""
        fr_host = (ref.idx.seq(contig, lj - 1, lj - 1 + 2000) or "") if ref is not None and contig and lj is not None else ""
    out = ExtendResult(res_r.seed_r, res_l.seed_l, max(res_r.rounds, res_l.rounds), None)
    out.used = set(res_r.used) | set(res_l.used)
    out.recruited = {**res_l.recruited, **res_r.recruited}
    out.carrier_depth = {"R": res_r.carrier_depth.get("R"), "L": res_l.carrier_depth.get("L")}
    landed_r, landed_l = res_r.landed.get("R"), res_l.landed.get("L")
    named = ""
    if junctions is not None and landed_r is None and landed_l is None:
        A, B = junctions
        at_r, at_l = res_r.reentry_at.get("R"), res_l.reentry_at.get("L")
        if (at_r is not None and at_l is not None and at_r[0] == contig and at_l[0] == contig
                and abs(at_r[1] - B) <= reentry_slack and abs(at_l[1] - A) <= reentry_slack):
            landed_r, landed_l = res_r.seed_r, res_l.seed_l          # each walk was cut where its material ends
            named = f"the R walk walks off into the host at {at_r[1]}, the L walk at {at_l[1]}: "
    if landed_r is not None and landed_l is not None:
        cr, cl = landed_r, landed_l
        ok1, why1 = walk_agrees(cr, cl, "L", min_identity=min_identity)
        ok2, why2 = walk_agrees(cl, cr, "R", min_identity=min_identity)
        if not (ok1 and ok2):
            return _no(f"both walks re-enter at each other's junction but disagree ({why1 if not ok1 else why2})")
        if unproven_self_copy(cr, pool, fl_host, fr_host, min_identity=min_identity) is not None:
            return _no("the joined allele holds a copy of itself no read proves (M57)")
        out.seed_r, out.seed_l = cr, cl
        out.status, out.reentry_seq, out.reentry_side = "reentry_both", cr, "both"
        out.landed = {"R": cr, "L": cl}
        out.reentry_note = f"{named}both walks re-enter at their partner breakpoints and agree ({why1}; {why2})"
        return out
    if res_r.landed or res_l.landed:
        return _no("a walk landed at its own pair's partner breakpoint")
    if junctions is not None and (res_r.contested.get("R") or res_l.contested.get("L")):
        # review M2: a walk whose end the reads continue into more than one host locus (`contested_entry`) holds
        # material another locus of this sample carries; two walks of DIFFERENT breakpoints overlapping in it show
        # the same sequence, not one molecule (M26's rule, with the sample's own reads in place of the reference's
        # copies). Two insertions of one element 60 kb apart were otherwise closed as the replacement between them.
        return _no("a walk's end is shared by more than one host locus (walk-off contested): an overlap in it is "
                   "no evidence of one molecule")
    br = bridge_tails({"R": res_r.seed_r}, {"L": res_l.seed_l}, min_overlap=bridge_min_overlap, min_identity=min_identity,
                      flank_l=fl_host or None, flank_r=fr_host or None)
    if br is None:
        return _no("the walks do not overlap")
    if (ref is not None and contig is not None and ref.seq_is_shared(br.overlap_seq)) or \
            overlap_is_shared(pool, br.seq, br.r_start, br.r_start + br.overlap, fl_host, fr_host):
        return _no(f"the walks overlap by {br.overlap} bp inside a repeat copy, a sequence the genome carries more than once or the pool's reads carry in another context (M26 / M145)")
    braked_sides = [s_ for s_, r_ in (("R", res_r), ("L", res_l)) if s_ in r_.braked]
    if braked_sides:
        # round 28, item 3: the brake stopped a walk; the meeting is the reads' to prove (`_overlap_ok`'s rule)
        carriers = min((res_r if s_ == "R" else res_l).carrier_depth.get(s_) or 0 for s_ in braked_sides)
        if carriers < closure_min:
            return _no(f"a walk was stopped by the high-copy brake and its junction has {carriers} host carriers, below {closure_min}: no meeting")
        n_here, n_all = meeting_evidence(br.seq, (br.r_start, br.r_start + br.overlap), pool, fl_host, fr_host, ref=ref,
                                         min_identity=min_identity)
        if n_here < closure_min:
            return _no(f"a walk was stopped by the high-copy brake and {n_here} reads of this genome cross the walks' meeting "
                       f"({n_all} in all), below {closure_min}: no meeting")
        out.closure_reads = n_here
        out.brake_note = (f"overlap of {br.overlap} bp runs through the {'+'.join(braked_sides)} walk's brake-stopped tip: a meeting, "
                          f"{n_here} reads of this genome cross it ({n_all} in all), {carriers} host carriers at the stopped junction")
        out.braked = {s_: (res_r if s_ == "R" else res_l).braked[s_] for s_ in braked_sides}
    if unproven_self_copy(br.seq, pool, fl_host, fr_host, min_identity=min_identity) is not None:
        return _no("the joined allele holds a copy of itself no read proves (M57)")
    out.bridged, out.status = br, "bridged"
    return out


def self_reentry(res: ExtendResult, side: str, junction: int, contig: str, pool, ref=None, min_identity: float = 0.99,
                 reentry_slack: int = REENTRY_SLACK, why: Optional[list] = None) -> Optional[tuple]:
    """Decision 2 (shuai, 2026-10-09): does a one-sided walk close the site by re-entering the host on its own side?
    It does when the walk walked off into the host (`reentry_at`, a placed host chain of a tip length, `walk_off`, a
    plus-strand walk-off only) on its own contig, either within `reentry_slack` of the base after its own junction
    (R: junction + 1, L: junction - 1: the insertion seen from one side, round 5's reentry_self) or FARTHER on the
    host side (R: past its junction, L: before it; M180 second form, 2026-11-04): the walk's material then stands
    between its junction and the landing in place of the host bases between them, a replacement (or a deletion with
    material) that `as_pair` writes as the REP_PAIR of junction + 1 .. landing - 1 and the graph tests on the reads
    crossing both junctions. Before, a far walk-off only named a far anchor for part B's pairing, and a replacement
    allele reached refine as a one-sided BND of the right length (the overlap grid's REP 286466-288465: the R walk
    from 286465 entered the host at 288466 after 9,002 bp). A walk-off on the WRONG side (R landing before its own
    junction, L after it) is a duplication-like geometry, not a re-entry, and is left to part B. The walked novel part
    (the allele) must hold no copy of itself that no read proves (M57, `unproven_self_copy`, with the host flanks at
    the two junctions; review M1(a): a walk that went round a circulating or tandem element before walking off at its
    own breakpoint holds the element more than once). Returns (A, B) - the R junction's last aligned base and the L
    junction's first aligned base, as `rejoin_walks` takes them - or None, the reason appended to `why`."""
    def _no(reason: str):
        if why is not None:
            why.append(reason)
        return None
    at = res.reentry_at.get(side)
    tail = res.seed_r if side == "R" else res.seed_l
    own_j = junction + 1 if side == "R" else junction - 1     # the host base a walk through the insertion meets first
    if at is None or at[0] != contig or not tail:
        return None
    if abs(at[1] - own_j) > reentry_slack:
        host_side = at[1] > own_j if side == "R" else at[1] < own_j
        if not host_side:
            return None
        # a replacement's landing is proven by the walk's OWN material meeting the host: (a) material that holds the
        # host between the junction and the landing walked THROUGH an embedded host block (stress_cpr s2 202623: IS,
        # then 878 bp of host, then part of the next insertion's element, "landing" past that element): the landing
        # it missed was the block's start, and the row stays one-sided; (b) material that --ref holds elsewhere at the
        # landing is the element's own sequence, which any copy of the element meets the host with (M145's rule for
        # every meeting of two walks): repeat_arena rel12 519128 walked 10 kb of a host-derived 24 kb element and
        # entered the host at the insertion site 178 kb away (697421), the other site's junction, not this walk's. The
        # element has ONE placement in --ref (its source segment) and sits in the reads at every insertion site, so
        # the material at the landing must be NOVEL to --ref (no placement at all, `count_copies` = 0); a host-derived
        # material's landing stays a far anchor for the pairing of walked sides, as before
        if ref is not None:
            lo, hi = (own_j, at[1] - 1) if side == "R" else (at[1] + 1, own_j)       # the replaced host, 1-based closed
            if hi - lo + 1 >= 100:
                host = ref.idx.seq(contig, lo - 1, hi) or ""
                held = shared_material(tail, [("host", host)])
                if held and sum(e - s for _, s, e in held) * 2 >= len(host):
                    return _no(f"the walk's material holds {sum(e - s for _, s, e in held)} of the {len(host)} host bases between "
                               f"its junction and the landing {at[1]}: an embedded host block, no replacement")
            w = min(len(tail), 1000)
            edge = tail[-w:] if side == "R" else tail[:w]
            if w >= 100 and ref.count_copies(edge, "ref", None, 0.95, 0.9) >= 1:
                return _no(f"the material at the landing {at[1]} ({w} bp) is reference sequence from elsewhere: the landing "
                           f"is a copy's, not this walk's (M145)")
            # (c) the reads holding the material's end continue into another host, on this contig or another (a
            # relative genome assembled as its own contig): the material is shared by more than one molecule and the
            # walk's read choice named the landing (review M2's test, over every contig)
            fl = (ref.idx.seq(contig, max(0, junction - 2000), junction) or "") if side == "R" else \
                 (ref.idx.seq(contig, junction - 1, junction - 1 + 2000) or "")
            c_ = contested_entry(tail, side, contig, at[1], "+", pool, ref, fl, min_identity=min_identity,
                                 slack=reentry_slack, any_contig=True)
            if c_ is not None:
                return _no(c_)
    A, B = (junction, at[1]) if side == "R" else (at[1], junction)
    fl = (ref.idx.seq(contig, max(0, A - 2000), A) or "") if ref is not None else ""
    fr = (ref.idx.seq(contig, B - 1, B - 1 + 2000) or "") if ref is not None else ""
    sc = unproven_self_copy(tail, pool, fl, fr, min_identity=min_identity)
    if sc is not None:
        return _no(f"the walk walks off at its own breakpoint but {sc[0]} (M57)")
    return A, B


def shared_material(seq: str, materials: list, min_len: int = 300, min_identity: float = 0.99) -> list:
    """M157 (2026-10-09, real panel 2678_C 227230): the stretches of `seq` that another allele of the same site also
    carries: every alignment (map-hifi, either strand) of a material of `materials` [(label, sequence)] onto `seq`
    with >= `min_len` matching bases at >= `min_identity`. Returns [(label, s_st, s_en)] in `seq` coordinates
    (0-based, half-open). Two molecules meeting inside sequence both carry are not one molecule (M145's principle at
    one site, between the alleles of the site itself)."""
    if not seq or len(seq) < min_len or not materials:
        return []
    al = mappy.Aligner(seq=seq, preset=platform.active().map_preset, n_threads=1)
    out = []
    for label, m in materials:
        if not m or len(m) < min_len:
            continue
        for h in al.map(m):
            if h.mlen >= min_len and h.mlen / max(h.blen, 1) >= min_identity:
                out.append((label, h.r_st, h.r_en))
    return out


def side_view(res: ExtendResult, side: str) -> ExtendResult:
    """One side of a walk (a pair row's R or L walk) as a one-sided result, for the pairing of walked sides
    (`rejoin_walks`): the side's seed, landing, brake, far anchor, walk-off position, carrier depth and recruited
    reads; the other side empty."""
    out = ExtendResult(res.seed_r if side == "R" else "", res.seed_l if side == "L" else "", res.rounds, None)
    out.one_sided = side
    out.status = res.status
    out.used = set(res.used)
    out.recruited = {k: v for k, v in res.recruited.items() if v.get("side") == side}
    out.carrier_depth = {side: res.carrier_depth.get(side)}
    for attr in ("landed", "braked", "far_anchor", "reentry_at", "anchored", "contested"):
        d = getattr(res, attr)
        if side in d:
            getattr(out, attr)[side] = d[side]
    return out


@dataclass
class WalkSide:
    """A walked breakpoint side offered to the pairing pass: `pos` = the R walk's last aligned base (A) / the L walk's
    first aligned base (B), 1-based; `res` its walk (one-sided: `side_view` of a pair walk, or a one-sided walk)."""
    key: object
    contig: str
    side: str
    pos: int
    res: ExtendResult


def pairing_candidates(sides: list, clip_tol: int = 500, nearest: int = 5, reentry_slack: int = REENTRY_SLACK,
                       exclude=None) -> set:
    """The (R key, L key) pairs the walks of walked breakpoints are judged on (shuai, 2026-10-09). For each R walk at A
    the L walks at B >= A - clip_tol on its contig (orientation: the L reads re-enter after the R reads leave, or up to
    clip_tol before, M55's target-site duplication), the `nearest` by |B - A|, PLUS every L walk within reentry_slack
    of the host position the R walk's walk-off names (`reentry_at`), whatever the distance; the mirror for each L
    walk. Distance only bounds the search: the closure is decided by the walks (`rejoin_walks`). `exclude(r, l)`:
    a pair never offered (a row's own two sides, already judged by its own walk)."""
    out = set()
    by_contig: dict = {}
    for s in sides:
        by_contig.setdefault(s.contig, []).append(s)
    for c, ss in by_contig.items():
        R = [s for s in ss if s.side == "R"]
        L = [s for s in ss if s.side == "L"]

        def ok(r, l):
            return l.pos >= r.pos - clip_tol and not (exclude is not None and exclude(r.key, l.key))
        for r in R:
            comp = sorted((l for l in L if ok(r, l)), key=lambda l: (abs(l.pos - r.pos), l.pos))
            out.update((r.key, l.key) for l in comp[:nearest])
            at = r.res.reentry_at.get("R")
            if at is not None and at[0] == c:
                out.update((r.key, l.key) for l in L if ok(r, l) and abs(l.pos - at[1]) <= reentry_slack)
        for l in L:
            comp = sorted((r for r in R if ok(r, l)), key=lambda r: (abs(l.pos - r.pos), -r.pos))
            out.update((r.key, l.key) for r in comp[:nearest])
            at = l.res.reentry_at.get("L")
            if at is not None and at[0] == c:
                out.update((r.key, l.key) for r in R if ok(r, l) and abs(r.pos - at[1]) <= reentry_slack)
    return out


def _closure_rank(rj: ExtendResult) -> tuple:
    """A re-entry closure of both walks first, then the longer overlap."""
    return (0, 0) if rj.status == "reentry_both" else (1, -rj.bridged.overlap)


def _tied(a: ExtendResult, b: ExtendResult, min_identity: float) -> bool:
    """Two closures of one walk the walks cannot tell apart: both re-entries, or two overlaps whose lengths differ
    by no more than sequencing error makes between two reads of one element (`bridge.error_budget`)."""
    from .bridge import error_budget
    if a.status == "reentry_both" or b.status == "reentry_both":
        return a.status == b.status
    oa, ob = a.bridged.overlap, b.bridged.overlap
    return abs(oa - ob) <= error_budget(max(oa, ob), min_identity)


def assign_walk_pairs(tries: list, min_identity: float = 0.99) -> tuple:
    """The global assignment of walk closures on a contig (DESIGN.md 2026-09-15: mutual best, unique partner).
    `tries` = [(R key, L key, closure)]. A walk whose best two closures are tied (`_tied`) has more than one partner
    the walks fit equally: a multi-copy element, flagged and paired with neither (the flag is computed on all its
    closures, before any pair is taken). Among the others, an R and an L walk pair when each is the other's best
    (`_closure_rank`); taken walks leave, and the rest is ranked again. Returns ([(R key, L key, closure)],
    {flagged key: number of tied partners})."""
    per: dict = {}
    for r, l, rj in tries:
        per.setdefault(r, []).append(rj)
        per.setdefault(l, []).append(rj)
    flagged = {}
    for k, lst in per.items():
        lst = sorted(lst, key=_closure_rank)
        if len(lst) >= 2 and _tied(lst[0], lst[1], min_identity):
            flagged[k] = sum(1 for x in lst if _tied(lst[0], x, min_identity))
    left = [t for t in tries if t[0] not in flagged and t[1] not in flagged]
    accepted = []
    while left:
        best_r, best_l = {}, {}
        for t in left:
            k = _closure_rank(t[2])
            if t[0] not in best_r or k < _closure_rank(best_r[t[0]][2]):
                best_r[t[0]] = t
            if t[1] not in best_l or k < _closure_rank(best_l[t[1]][2]):
                best_l[t[1]] = t
        new = [t for r, t in best_r.items() if best_l[t[1]][0] == r]
        if not new:
            break
        accepted += new
        used = {t[0] for t in new} | {t[1] for t in new}
        left = [t for t in left if t[0] not in used and t[1] not in used]
    return accepted, flagged


def _brake_tip(pool, tip_len: int, quantile: float) -> Optional[int]:
    """The brake window: min(tip_len, the pool's read-length quantile). A read must cover the window AND run past
    the seed, so the quantile is a low one (0.25: three reads in four are longer than the window); the median
    would leave half the reads unable to count by length alone. A dict pool (tests) is measured directly."""
    if not quantile:
        return None
    if hasattr(pool, "length_quantile"):
        q = pool.length_quantile(quantile)
    else:
        lens = sorted(len(v) for v in pool.values())
        q = lens[min(len(lens) - 1, int(quantile * len(lens)))] if lens else 0
    return min(tip_len, q) if q else None
