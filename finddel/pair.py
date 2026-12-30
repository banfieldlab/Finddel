"""The reference index of the extension and of every landing test (`RefIndex`).

`finddel pair` (2026-09-15: one-sided breakpoints extended independently by `extend.extend_side` and paired by the
overlap of the extensions / reference re-entry) was retired on 2026-10-09: no pipeline stage called it after the
haplotype-first series, and its walker had none of the guards a walk now has (walk_off, the high-copy brake, the
repeat-seed anchor). One-sided breakpoints are walked by `extend.extend_insertion(..., one_sided=side)` and paired
by their walks in `finddel extend` (cmd_extend's `_pair_walked_sides`, the same 2026-09-15 rule: orientation filter,
sequence evidence only, mutual best, unique partner). All coordinates 1-based.
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import mappy
import pysam

from . import platform

SV_FLOOR = 50   # bases: the project's structural-variant floor; an indel this long is another allele, never divergence

# Counters of `finddel big-events --profile` (molecules._prof_begin resets them per breakend group): seq_is_repeat
# calls and cache misses. Plain integers, read by no output path.
PROF: dict = {"seq_is_repeat": 0, "seq_is_repeat_miss": 0}


class _ChainHit(NamedTuple):
    ctg: str
    r_st: int
    r_en: int
    q_st: int
    q_en: int
    strand: int
    mlen: int
    blen: int


class RefIndex:
    """minimap2 index of the reference, used to detect re-entry of an extension into the reference.

    Every method that turns a hit into a position (`_junction`, `tail_reentry`, `scan_reference`) skips hits the
    aligner placed with MAPQ < `min_mapq`. The rule is the one 2026-09-18 set for a read's SA segments and round 11
    for a partner contig's blocks: a placement minimap2 itself declares arbitrary is one copy of a repeat and says
    nothing about where the sequence belongs. Found on susan2 3366_C (2026-09-21): two 1.2-2.0 kb reads made of an
    inverted PAIR of a 1,448 bp IS from another genome aligned with their first IS to copy 7 of nine on the contig;
    their clipped second IS landed, at identity 0.997 and MAPQ 0, on any copy in the opposite orientation, and the
    85,004 bp between two copies (a 23S/5S operon, tRNA ligases, enolase, 90 CDS, at full depth) became a
    deletion. The scope is the analysed contig on purpose: a deletion needs both breakpoints on it, so the copies
    that can be confused are the copies ON it, and MAPQ is strand-agnostic, so two copies in any orientation
    already zero an element-only tail; with one copy the tail can only land back on the read's own copy, which the
    direction rule excludes. Copies on other contigs / genomes are the SOURCE of such reads, not other landings.

    MAPQ is necessary, not sufficient. Measured on a six-copy contig: a 424 bp tail EQUAL to one copy scores MAPQ 46
    when the copies differ by 1 % and 60 when they differ by 2 %, because map-hifi then does not even report the
    other copies as secondary chains. Such a tail is the normal product of a fragmented assembly: the family's
    other copies sit on contigs Finddel never sees, and a read from one of them matches whichever copy on the
    analysed contig happens to be closest. So the second condition (`_block_is_repeat`) asks the REFERENCE: does
    the block the tail landed on have another copy on the contig (all-chains index, identity >= 0.95, covering the
    block within 100 bp at each end)? A landing wholly inside such a block is one copy of a repeat whatever its
    MAPQ; a block that runs past the copy into sequence the other copies do not have is the read's own
    continuation (the P1b reading of "the read continues on the reference here", now applied to repeats)."""
    MM_F_ALL_CHAINS = 0x800000

    def __init__(self, fasta: str, min_mapq: int = 20, repeat_check: bool = True, all_chains=None):
        self.fasta = fasta
        self.min_mapq = min_mapq
        self.repeat_check = repeat_check
        self._block_cache: dict = {}
        self._seq_cache: dict = {}         # seq_is_repeat's answers, keyed by a digest of the query
        self._chains_cache: dict = {}      # _block_is_repeat's all-chains hits, keyed by a digest of the block
        self._idx = None
        self._all = all_chains           # an all-chains index of the same FASTA to share (refine's), else built on first use
        self._scan = None
        self._fa = None

    def _mq(self, min_mapq):
        return self.min_mapq if min_mapq is None else min_mapq

    @property
    def idx(self):
        """The map-hifi index (landings, tail trimming, the extension's re-entry tests). Built on first use: a
        RefIndex that only answers `block_is_repeat` (signals.py, round 13) needs the all-chains index alone, and
        on a 2 Gb metagenome assembly each index is minutes and gigabytes."""
        if self._idx is None:
            self._idx = mappy.Aligner(self.fasta, preset=platform.active().map_preset)
            if not self._idx:
                raise RuntimeError("cannot index " + self.fasta)
        return self._idx

    def _seq(self, contig: str, r_st: int, r_en: int) -> Optional[str]:
        """Reference bases [r_st, r_en) from the FASTA (pysam, .fai) without building the map-hifi index; the
        index's own `seq` is the fallback when the FASTA cannot be indexed in place."""
        if self._fa is None:
            try:
                self._fa = pysam.FastaFile(self.fasta)
            except (OSError, ValueError):
                self._fa = False
        if self._fa:
            try:
                return self._fa.fetch(contig, max(0, r_st), r_en)
            except (KeyError, ValueError):
                return None
        return self.idx.seq(contig, r_st, r_en)

    @property
    def scan_idx(self):
        """asm20 index of the same FASTA, for the whole-extension self-scan ONLY (M17, round 24). A walk that
        entered a divergent RELATIVE's version of this contig is invisible to map-hifi, which is tuned for
        same-strain reads: 108_C 540848's 110,919 bp tail is 96 % of 108_C:551406-632627 at mlen / blen 0.740,
        2678_C 591585's at 0.809, 928_C 376230's at 0.666 (the 2026-09-20 diagnosis, measured with asm20), and
        map-hifi either saw nothing or named a short repeat copy inside the tail. Measured again per aligned column
        (2026-10-09, review H1) those chains are the host at 0.982-1.000 carrying one to four >= 50 bp indels (108_C
        540848: 25,787 bp in two): map-hifi missed them for the indels, not for divergence (`host_blocks`, M151).
        Lazy and cached like the others; map-hifi stays for tail trimming and the tip re-entry tests."""
        if self._scan is None:
            self._scan = mappy.Aligner(self.fasta, preset="asm20")
            if not self._scan:
                raise RuntimeError("cannot index " + self.fasta)
        return self._scan

    @property
    def all_chains(self):
        """Second index of the same FASTA that keeps every chain (`refine.py` builds its repeat verdict on the same
        flags): the only way to see copies that map-hifi's secondary selection drops."""
        if self._all is None:
            self._all = mappy.Aligner(self.fasta,
                                      preset=platform.active().map_preset, extra_flags=self.MM_F_ALL_CHAINS, best_n=200)
        return self._all

    # ------------------------------------------------------------------ the one placement oracle (round 28, item 4)
    # Every repeat / uniqueness question RefIndex answers is "where does this sequence place, and how often":
    #   placements(seq, scope)      the raw hits (all chains) of a query on one index, memoized by the query's digest
    #   count_copies(...)           placements covering >= `cover` of the query at identity >= `min_identity`,
    #                               either strand, optionally on one contig, counted up to 2
    #   seq_is_repeat(seq, contig)  count_copies(seq, "contig", contig) >= 2       (the query's own locus counts as one)
    #   _block_is_repeat(...)       placements(block seq, "contig") with the block's own placement excluded by
    #                               coordinates / diagonal and a per-end coverage tolerance (a landing's rule)
    # Policies by caller (each pinned by tests/test_pair.py, test_trim_tail.py, test_extend.py; none changed here):
    #   signals / haplotype / refine `block_is_repeat`   block, contig scope, 0.95, tol min(100, max(10, n // 10)) per end
    #   _junction / tail_reentry / host_blocks           MAPQ >= min_mapq AND not _block_is_repeat (landings)
    #   extend repeat_seed_anchor, molecules landings     seq_is_repeat (contig scope: the confusable copies of a landing
    #   / absorb tests, translocation `_adjacency`         are those on the analysed contig, class docstring)
    #   seq_is_shared(seq)          count_copies(seq, "contig", None) >= 2         (the genome, every contig; round 14 (b))
    #   the five bridge / meeting sites (extend 3x, molecules resolve_one_sided, translocation _material_junctions):
    #                               seq_is_shared (the genome's copies) OR pool.overlap_is_shared, outside RefIndex
    #                               (M145 in read form, 2026-11-04: the reads carrying the overlap in another context,
    #                               wherever the element's copies are in the metagenome)
    # Outside RefIndex and deliberately so: refine's anchor verdict (edlib identity in a +-100 bp window, same-strand
    # rule for non-INV rows, its own best_n 1000 index that this class shares when handed `all_chains=`),
    # extend `_self_copy_pair` (minimap2 -DP, direct strand) and `host_blocks`' identity without >= 50 bp indels (M151).
    # Known blindness: `all_chains` has no hit for a short query made of minimizers above the occurrence cutoff
    # (minimap2 keeps about one seed per 500 bp of such a stretch and a map-hifi chain needs three); the context test
    # carries the walks' material around the overlap for that reason (finddel/pool.py `overlap_is_shared`).

    def placements(self, seq: str, scope: str = "contig") -> tuple:
        """Every all-chains hit of `seq` on `all_chains` (best_n 200, or refine's best_n 1000 index when shared;
        `scope` is "contig", the one index left since M145's copy count moved to the pool). Memoized by a digest of the
        sequence and the scope, never by coordinates: inside a tandem array blocks at different positions are the same
        string, and a block is asked again with other bars; the mapping is a pure function of the sequence, the
        coordinate and identity tests are applied per call (fp d100_none, 2026-10-08: 50 of 105 mappings were of a
        block sequence already mapped, half of the function's time; d30_events 17 of 87)."""
        import hashlib
        key = (hashlib.blake2b(seq.encode(), digest_size=20).digest(), len(seq), scope)
        cache = self.__dict__.setdefault("_chains_cache", {})
        hit = cache.get(key)
        if hit is None:
            idx = self.all_chains
            hit = tuple(_ChainHit(h.ctg, h.r_st, h.r_en, h.q_st, h.q_en, h.strand, h.mlen, h.blen) for h in idx.map(seq))
            if len(cache) >= 20000:
                cache.clear()
            cache[key] = hit
        return hit

    def count_copies(self, seq: str, scope: str = "contig", contig: Optional[str] = None, min_identity: float = 0.95,
                     cover: float = 0.9, limit: int = 2) -> int:
        """Placements of `seq` (on `contig` when given, either strand) covering >= `cover` of it at identity
        >= `min_identity` (mlen / blen), counted up to `limit`. The query's own locus, when it is in the reference,
        is one of them."""
        n = 0
        for h in self.placements(seq, scope):
            if contig is not None and h.ctg != contig:
                continue
            if h.q_en - h.q_st >= cover * len(seq) and h.mlen / max(h.blen, 1) >= min_identity:
                n += 1
                if n >= limit:
                    break
        return n

    def seq_is_shared(self, seq: str, min_identity: float = 0.95, cover: float = 0.9) -> bool:
        """Does a QUERY occur twice or more in the GENOME (--ref: every contig, either strand; each placement
        covering >= `cover` of it at identity >= `min_identity`, on `all_chains`)? Round 14 (b)'s half of the meeting
        test of two walks: an overlap inside a repeat copy of the genome joins two walks at a repeat copy, not at a
        junction. The other half, the copies in the rest of the metagenome, is the read pool's (`pool.overlap_is_shared`,
        M145 in read form, 2026-11-04; before, this method counted over the whole assembly on a one-seed index).
        Blindness, stated: a short query made of minimizers above the index's occurrence cutoff has no hit here (the
        context test carries the walks' material around the overlap for that reason)."""
        if len(seq) < 100:
            return False
        import hashlib
        key = (hashlib.blake2b(seq.encode(), digest_size=20).digest(), len(seq), min_identity, cover)
        cache = self.__dict__.setdefault("_shared_cache", {})
        hit = cache.get(key)
        if hit is not None:
            return hit
        found = self.count_copies(seq, "contig", None, min_identity, cover) >= 2
        if len(cache) >= 200000:
            cache.clear()
        cache[key] = found
        return found

    def _block_is_repeat(self, contig: str, r_st: int, r_en: int, min_identity: float = 0.95, slack: int = 100,
                         enabled: Optional[bool] = None) -> bool:
        """Does the reference block [r_st, r_en) have ANOTHER copy on `contig` that covers it (up to `slack` bp at
        each end) at identity >= min_identity? Then a tail or tip landing wholly on this block is one copy of a
        repeat and says nothing about where the read continues. Self-hits (the block itself) are skipped; a copy
        shifted by one unit of a tandem array counts, since inside an array no landing names a unit."""
        if not (self.repeat_check if enabled is None else enabled) or r_en - r_st <= 0:
            return False
        key = (contig, r_st, r_en, min_identity, slack)
        hit = self._block_cache.get(key)
        if hit is not None:
            return hit
        seg = self._seq(contig, r_st, r_en)
        found = False
        if seg:
            n = len(seg); tol = min(slack, max(10, n // 10))
            for h in self._chains_of(seg):
                if h.ctg != contig or (abs(h.r_st - r_st) <= 50 and abs(h.r_en - r_en) <= 50):
                    continue
                if h.strand == 1 and abs((h.r_st - h.q_st) - r_st) <= 50:
                    # the block itself once more, as a partial chain on its own diagonal (mappy returns such
                    # sub-chains for a block holding a short tandem repeat): not another copy (2026-09-23,
                    # Sacchari-3 936453: a 1,090 bp block re-chained from its 57th base was "a copy" and the read
                    # carrying the 7,938 bp curated sequence as its tail lost its anchor)
                    continue
                if h.q_st <= tol and n - h.q_en <= tol and h.mlen / max(h.blen, 1) >= min_identity:
                    found = True
                    break
        if len(self._block_cache) >= 200000:      # many reads share one placement (the same copy); bounded memory
            self._block_cache.clear()
        self._block_cache[key] = found
        return found

    def _chains_of(self, seq: str) -> tuple:
        """`placements(seq, "contig")`: the all-chains hits `_block_is_repeat` reads."""
        return self.placements(seq, "contig")

    def seq_is_repeat(self, seq: str, contig: str, min_identity: float = 0.95, cover: float = 0.9) -> bool:
        """Does a QUERY sequence - a seed, an overlap - have two or more placements on `contig`, each covering
        >= `cover` of it at identity >= `min_identity`, on either strand? Then the sequence lies wholly inside a
        block the contig carries more than once and names no position by itself: the read side of the rule
        `_block_is_repeat` applies to the reference side (round 14, DESIGN.md 2026-09-22, susan 2256_C: both seeds
        of a 47 kb "insert" were one 2.4 kb element with 16 copies on the contig, in opposite orientations)."""
        PROF["seq_is_repeat"] += 1
        if len(seq) < 100:
            return False
        # A pure function of (seq, contig, bars): big-events asks it for every read's far side at every breakend
        # group and again for the sub-alleles of _split_landing, and neighbouring groups share reads (2,739 calls,
        # 15 s on stress_cpr s1, 2026-10-07). The key is a digest of the sequence, not the sequence.
        import hashlib
        key = (hashlib.blake2b(seq.encode(), digest_size=20).digest(), len(seq), contig, min_identity, cover)
        hit = self._seq_cache.get(key)
        if hit is not None:
            return hit
        PROF["seq_is_repeat_miss"] += 1
        found = self.count_copies(seq, "contig", contig, min_identity, cover) >= 2
        if len(self._seq_cache) >= 200000:
            self._seq_cache.clear()
        self._seq_cache[key] = found
        return found

    def contig_length(self, contig: str) -> Optional[int]:
        """Length of `contig` from the FASTA index (None when unknown)."""
        if self._fa is None:
            self._seq(contig, 0, 1)
        if self._fa:
            try:
                return self._fa.get_reference_length(contig)
            except (KeyError, ValueError):
                return None
        return None

    def block_seq(self, contig: str, r_st: int, r_en: int) -> Optional[str]:
        """Public form of `_seq` (signals.py recomputes a stripped read's identity with it). 0-based half-open."""
        return self._seq(contig, r_st, r_en)

    def block_is_repeat(self, contig: str, r_st: int, r_en: int) -> bool:
        """Public form of `_block_is_repeat` for callers outside this class (signals.py tests every supplementary
        segment's placed block with it, round 13). 0-based half-open block, the aligner's own coordinates."""
        return self._block_is_repeat(contig, r_st, r_en, enabled=True)

    def _junction(self, ext: str, contig: str, side: str, bp: int, min_match: int = 500, min_mapq: Optional[int] = None):
        """Locate where an extension re-enters the reference. Windows grow until the junction lies INSIDE the window
        (an alignment that starts/ends strictly inside the window), so the flank already appended past the junction
        does not bias the position. R side: returns (B, novel_len) with B = ref start of the flank alignment;
        L side (reference orientation, grows at its start): returns (A, novel_len) with A = ref end.
        A hit with MAPQ < min_mapq is one copy of a repeat and is not a re-entry (class docstring)."""
        n = len(ext); mq = self._mq(min_mapq)
        for w in (3000, 8000, 20000, 50000, 120000, n):
            w = min(w, n)
            tip = ext[-w:] if side == "R" else ext[:w]
            best = None
            for h in self.idx.map(tip):
                if h.ctg != contig or h.strand != 1 or h.mlen < min_match or h.mapq < mq:
                    continue
                if side == "R" and len(tip) - h.q_en <= 100 and h.r_st >= bp - 100:
                    if (best is None or h.q_st < best.q_st) and not self._block_is_repeat(contig, h.r_st, h.r_en):
                        best = h
                if side == "L" and h.q_st <= 100 and h.r_en <= bp + 100:
                    if (best is None or h.q_en > best.q_en) and not self._block_is_repeat(contig, h.r_st, h.r_en):
                        best = h
            if best is None:
                return None
            if side == "R" and (best.q_st > 100 or w == n):
                return best.r_st + 1, (n - w) + best.q_st      # 1-based first re-entered base
            if side == "L" and (len(tip) - best.q_en > 100 or w == n):
                return best.r_en, n - best.q_en                  # 1-based last base before the insertion
        return None

    def tail_reentry(self, tail: str, side: str, contig: str, pos: int, min_match: int = 300,
                     min_mapq: Optional[int] = None, repeat_check: Optional[bool] = None):
        """Where a clipped tail re-enters the reference, and what of it precedes that.

        Aligners do not always emit a supplementary alignment for the part of a read that re-anchors on the
        reference after an insertion (pbmm2 often does not), so SA-based trimming (signals._novel_clip) can leave
        reference flank inside a tail. Here the tail itself is mapped:
        R tail (reads leaving at pos): where it re-enters the reference downstream on the + strand;
        L tail (reads re-entering at pos, reference orientation): where its start aligns upstream.
        Returns (novel, ref_pos): the part of the tail before (R) / after (L) the re-entered block, and the
        1-based first re-entered base (R) / last base before the tail (L). None when the tail never re-enters
        this contig. The position is what tells an insertion from a deletion seen from one side: a tail that
        re-enters at the breakpoint ITSELF has crossed an insertion, a tail that re-enters further away has
        crossed a deletion. A hit placed with MAPQ < min_mapq is not a landing: minimap2 found another place
        on the contig that explains the same bases as well (class docstring; susan2 3366_C, 2026-09-21). Such a
        tail returns None like a tail that never re-enters, i.e. it stays novel in full - it IS the element. The
        same holds for a landing block that has another copy on the contig (`_block_is_repeat`), whatever its MAPQ."""
        if len(tail) < min_match:
            return None
        best = None; mq = self._mq(min_mapq)
        for h in self.idx.map(tail):
            if h.ctg != contig or h.strand != 1 or h.mlen < min_match or h.mapq < mq:
                continue
            # The block has to reach the END of the tail (R) / start at its BEGINNING (L): "the read comes back
            # here" means the read RUNS ON from that point, and the hit that covers the earliest part of the tail
            # is otherwise preferred. Without this rule any copy of the read's own inserted sequence lying
            # downstream of the breakpoint wins - an IS element with a second copy on the contig, the normal case
            # in a metagenome - so the element is trimmed off its own insertion and, since round 6 reads a landing
            # as the partner breakpoint, the copy is reported as a deletion reaching it. `_junction` applies the
            # same rule to extensions (2026-09-19).
            if side == "R" and h.r_st >= pos - 100 and len(tail) - h.q_en <= 100:
                if (best is None or h.q_st < best.q_st) and not self._block_is_repeat(contig, h.r_st, h.r_en, enabled=repeat_check):
                    best = h
            if side == "L" and h.r_en <= pos + 100 and h.q_st <= 100:
                if (best is None or h.q_en > best.q_en) and not self._block_is_repeat(contig, h.r_st, h.r_en, enabled=repeat_check):
                    best = h
        if best is None:
            return None
        return (tail[:best.q_st], best.r_st + 1) if side == "R" else (tail[best.q_en:], best.r_en)

    def trim_tail(self, tail: str, side: str, contig: str, pos: int, min_match: int = 300) -> str:
        """Novel part of a clipped tail (see `tail_reentry`); the whole tail when it never re-enters."""
        hit = self.tail_reentry(tail, side, contig, pos, min_match=min_match)
        return tail if hit is None else hit[0]

    def scan_reference(self, ext: str, side: str, min_block: int = 2000, min_identity: float = 0.95,
                       contig: Optional[str] = None, min_mapq: Optional[int] = None):
        """Where does an extension run INTO reference sequence, anywhere along its length?

        `_junction` only inspects the tip, so a crossing buried mid-round is missed and the extension then walks
        along the genome for as long as reads exist (susan 94_C:265664 assembled 91 kb + 120 kb that are 99.9 %
        identical to 94_C itself). This scans the whole extension and returns the crossing point:
        (novel_len, contig, ref_pos) where novel_len is how much of the extension precedes the reference block
        (R side; for the L side it is how much follows it), or None when no block of `min_block` matching bases
        exists. With `contig` set only that contig counts: an inserted element is normally present on OTHER contigs
        of the assembly (that is what makes it mobile), so matching those is expected and must not stop the walk;
        running back into the contig that carries the breakpoint is the runaway. A block placed with
        MAPQ < min_mapq is a copy of a repeat the contig holds more than once (or that the aligner places equally
        elsewhere) and does not say the walk is back in the host: it neither stops the walk nor names a position
        (class docstring; the 2026-09-20 diagnosis found `enters_reference` reporting a short repeat copy inside
        the tail instead of where the walk was).

        M17 (round 24): the scan runs on the asm20 index with NO identity ceiling. "Re-enters the host" has two
        tiers and the map-hifi scan saw only one: a walk that entered a divergent RELATIVE's chromosome
        (0.67-0.87 to this contig) recruited that relative's own self-consistent reads at 0.99+ per round, so
        the walk never measured a low identity anywhere - only the whole extension against the contig shows it.
        `min_identity` is kept in the signature for callers but no longer gates a hit: a >= min_block chain of
        matching bases on this contig, outside any repeat copy, is the host (or a version of it), whatever its
        divergence, and the walk cannot tell whose copy its reads are from there on."""
        blocks = self.host_blocks(ext, contig, min_block=min_block, min_mapq=min_mapq)
        if not blocks:
            return None
        if side == "R":
            b = min(blocks, key=lambda b: b[0])
            return b[0], b[2], b[3] if b[5] == 1 else b[4]
        b = max(blocks, key=lambda b: b[1])
        return len(ext) - b[1], b[2], b[4] if b[5] == 1 else b[3]

    def host_blocks(self, ext: str, contig: Optional[str] = None, min_block: int = 2000,
                    min_mapq: Optional[int] = None) -> list:
        """The placed host blocks of a walk: every asm20 chain (no identity ceiling, M17) of at least `min_block`
        matching bases, MAPQ >= min_mapq, on `contig` when given, outside any repeat copy. Each block is
        (q_st, q_en, contig, r_st, r_en, strand, identity) with 0-based half-open query coordinates and a 1-based
        closed reference interval (identity = matching bases over the block's alignment length less its indels of
        >= SV_FLOOR bases); `scan_reference` is the earliest (R) / latest (L) of them and
        `extend.walk_off` asks whether they hold the walk's tip."""
        if len(ext) < min_block:
            return []
        mq = self._mq(min_mapq)
        out = []
        for h in self.scan_idx.map(ext):
            if h.mlen < min_block or h.mapq < mq:
                continue
            if contig is not None and h.ctg != contig:
                continue
            if self._block_is_repeat(h.ctg, h.r_st, h.r_en):
                continue
            # identity with indels >= 50 bp (the project's SV floor) left out of the block length: a chain over the
            # host that carries another allele's insertion or deletion is the host, not a divergent relative's
            # chromosome (hostblock s1 1099803: a walk through a 1,030 bp IS insertion read mlen / blen = 0.82 and
            # `walk_off` named no host position, 2026-10-09)
            big = sum(ln for ln, op in (h.cigar or ()) if op in (1, 2) and ln >= SV_FLOOR)
            out.append((h.q_st, h.q_en, h.ctg, h.r_st + 1, h.r_en, h.strand, h.mlen / max(h.blen - big, 1)))
        return out

    def reentry_right(self, ext: str, contig: str, a_pos: int, **kw):
        return self._junction(ext, contig, "R", a_pos)

    def reentry_left(self, ext: str, contig: str, b_pos: int, **kw):
        return self._junction(ext, contig, "L", b_pos)
