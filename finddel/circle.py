"""Is an InDel's sequence also a free circle? (shuai 2026-09-25)

Some elements that are inserted or deleted in part of a population also exist as circular molecules that replicate
on their own: induced prophages, excised integrative elements, IS transposition circles (mock 96plex 7_C: a 50 kb
*Burkholderia* prophage at 1.9x the host depth, 45 reads across the excised circle's junction). A circle has one
junction the chromosome does not have: the element's END joined to its START. The test is the one of the curation
program /home/shuaiw/curation/backup/check_circular.py (reads that run off one end of the sequence into the other)
done by alignment: every pool read that may carry the junction is aligned to the element written as a circle.

For an element S (a deleted or duplicated interval of the reference, the complete insert of an INS / REP):
  probe    S written around the junction: S[-reach:] + S[:reach] when S is at least as long as the pool's longest
           read (`reach`), otherwise S repeated so that a read of that length fits, wrapping around the circle
           several times (junction points at every multiple of len(S)).
  crossing a read whose alignment covers >= MIN_EACH bases on both sides of a junction point at >= MIN_IDENTITY
           (the anchor and read standards of the extension).
  circle   a crossing read aligned END TO END: neither end of the read leaves the probe by >= MAX_OVERHANG bases
           (the pipeline's clip, big-events --min-clip) where the probe goes on. CIRC_READS counts these.
  other    a crossing read that leaves the circle inside the probe: a relocated piece (94_C: 994 bp of the element's
           end placed before its start, which the conservative DUP rule exists for), or a tandem copy in a
           chromosome whose flank the read reaches. CIRC_OTHER counts these.
The junction is untestable (status reference_junction, no read counted) when reads cannot tell a circle (M70,
2026-09-30): a DUP record is its own END -> START haplotype (hl S S hr) by definition; a host locus AWAY from the
record's own window ([start - reach, end + reach], the `region` the callers pass) that carries END -> START over
>= MIN_EACH bases per side belongs to a molecule the containment test below does not know and gates as before; and
END -> START inside the record's OWN molecule (a DR-flanked interval whose S = DR + body, a dimer insert, the unit
of the array the record sits in) gates only when no pool read can OUTRUN the shared window - `_shared_arms` maps
the integrated form against the probe, and min(arm) + each + MAX_OVERHANG must fit in `reach`. When a read can
outrun it the element IS tested (infant_3 12_C's DR-flanked resistance island, 2026-09-26, was untestable forever
before): the molecule's own reads are linear-explained below, escaping or wrapping reads count.

A circle read must be explained by the circle ALONE (M58, 2026-09-26): a circle-consistent read that a LINEAR molecule
known to exist contains end to end (>= MIN_IDENTITY, no read end unaligned by >= MAX_OVERHANG) proves nothing, because
the linear molecule explains it as well. The linear molecules are the integrated form (the host window around a
deleted / duplicated interval, the carrier haplotype of an insertion) and the molecules the crossing reads that leave
the circle show (CIRC_OTHER: a linear molecule that carries END -> START, e.g. a tandem copy in another genome), each
one seen by >= min support reads leaving at one base of the element, on either side. run2 soil_s4_1 390_C: the host's
last 3.2 kb before START repeat the element's end, so 36 host reads (1.0 on the host) also aligned end to end on the
probe (0.993-0.996); cow_bioreactor_2 90_C the mirror (the flank after END repeats the element's first 1.8 kb at
0.994); run2 cow_bioreactor_1 270_C / 22_C: IS66 elements that sit as head-to-tail dimers in two other
genomes, 87 / 37 reads left the circle into those genomes' flanks and the 8 / 2 "circle" reads lay inside the dimers.
Such reads are CIRC_LINEAR, not CIRC_READS.

With an att core O, the element is O + body in the reference (hl O body O hr) or inserted as O + body, and O + body
written as a circle IS the excised circle (attP carries one core), whichever rotation within the core the record
reports. The circle's reads cross into the core on the flank side too, but only for the core's length, far below
MIN_EACH, so the integrated form never crosses.

A read counts for the element that explains MORE of it (M69, 2026-09-30): fits are ranked by explained read bases
first and errors second, because absolute error counts are not comparable between alignments of different lengths -
an internally deleted sister copy shares the full element's junction context, explains only a read's junction window
with fewer errors, and stole the full element's circle reads before. Identical copies still tie exactly and share
their reads (the M08 rule).

CIRC_WRAPPED counts the CIRC_READS whose alignment spans more than one element length: a fragment of a MONOMER
circle is never longer than the element, so a wrapping read proves a multimer (dimer plasmid, rolling-circle
product, a tandem array no read escapes), not a monomer circle; for elements shorter than the reads ALL circle
evidence is of that kind, and elements below ~2 x MIN_EACH are invisible as monomers. CIRC_ASM (M71, 2026-09-30)
names up to three loci in OTHER contigs of the reference that carry END -> START contiguously (`_assembly_junctions`:
the probed cores are the index, the contigs stream through it) - information only, because an assembled circular
contig OF the free circle carries the junction too (cow_bioreactor_1 636_C's induced phage).

Limit (DESIGN.md "Circular form of an element"): when the element is longer than the reads, a tandem copy in a
chromosome and a free circle give the same reads; CIRCULAR then proves that END -> START exists in the sample, and a
free molecule only when reads are longer than the element (they then show the flank or wrap around). An identical
element circulating in another genome of the sample counts too: the test is about the sequence.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import mappy

from . import platform

MIN_EACH = 500          # bases on each side of the END -> START junction (the anchor standard)
MIN_IDENTITY = 0.99     # the read standard of the pool (carrier_depth, the extension)
MAX_OVERHANG = 300      # an unaligned read end this long leaves the circle (big-events --min-clip)
CORE = 1000             # bases of S on each side of the junction: recruitment query and untestable-junction test
DEPART_SLACK = 50       # reads of one linear molecule leave the circle at one base, give or take their alignment ends (refine max_shift)
MM_F_ALL_CHAINS = 0x800000


@dataclass
class CircleResult:
    status: str                       # circular / below_support / none / reference_junction
    reads: int = 0                    # crossing reads aligned end to end along the circle, explained by no linear molecule
    other: int = 0                    # crossing reads that leave the circle inside the probe
    examples: list = field(default_factory=list)
    linear: int = 0                   # circle-consistent reads a linear molecule contains end to end as well
    wrapped: int = 0                  # of `reads`: alignments spanning more than one element length (a multimer, never a monomer circle)
    asm: list = field(default_factory=list)   # contig:pos of OTHER contigs carrying END -> START (M71, information only)

    def info(self) -> list[str]:
        out = ["CIRCULAR"] if self.status == "circular" else []
        out += [f"CIRC_STATUS={self.status}"]
        if self.status != "reference_junction":
            out += [f"CIRC_READS={self.reads}", f"CIRC_OTHER={self.other}", f"CIRC_LINEAR={self.linear}",
                    f"CIRC_WRAPPED={self.wrapped}"]
            if self.examples:
                out.append("CIRC_EXAMPLES=" + "|".join(self.examples[:5]))
        if self.asm:
            out.append("CIRC_ASM=" + ",".join(self.asm[:3]))
        return out


HEADER = [
    '##INFO=<ID=CIRCULAR,Number=0,Type=Flag,Description="The element (deleted / duplicated interval, or complete insert) is also a circle: >= min support reads cross its END -> START junction and align end to end along it (finddel/circle.py)">',
    '##INFO=<ID=CIRC_STATUS,Number=1,Type=String,Description="Circle test of the element: circular, below_support (fewer circle reads than min support), none, or reference_junction (the host contig or the carrier haplotype already carries END -> START, e.g. a tandem array unit, a dimer insert or a DUP record: reads cannot tell a circle). Absent = not tested (LOWER_BOUND, BND, INV)">',
    '##INFO=<ID=CIRC_READS,Number=1,Type=Integer,Description="Pool reads crossing the element\'s END -> START junction (>= 500 bp each side, >= 0.99 identity), aligned end to end along the circularized element, and contained end to end in no linear molecule (the integrated form, a read that leaves the circle). When the element is longer than the reads a tandem copy in a chromosome no read reaches out of gives the same reads">',
    '##INFO=<ID=CIRC_OTHER,Number=1,Type=Integer,Description="Pool reads crossing the END -> START junction that leave the circle inside the probe (a relocated piece, or a tandem copy whose flank the read reaches); not counted as circle evidence">',
    '##INFO=<ID=CIRC_LINEAR,Number=1,Type=Integer,Description="Reads aligned end to end along the circle that a linear molecule also contains end to end (the host or carrier haplotype, or a CIRC_OTHER read): they prove no circle and are not in CIRC_READS">',
    '##INFO=<ID=CIRC_EXAMPLES,Number=.,Type=String,Description="Up to five of the CIRC_READS reads">',
    '##INFO=<ID=CIRC_WRAPPED,Number=1,Type=Integer,Description="Of CIRC_READS, reads whose alignment spans more than one full element length: they wrap the circle, which a fragment of a MONOMER circle (never longer than the element) cannot do - evidence of a multimer, a rolling-circle product or a tandem array, not of a monomer circle">',
    '##INFO=<ID=CIRC_ASM,Number=.,Type=String,Description="Up to three contig:pos of OTHER contigs of the reference that carry the element\'s END -> START junction contiguously (a tandem copy or dimer in another genome, or the free circle assembled as its own contig): the junction exists in the assembly; information only, the status does not change">',
]


def _crosses(h, junctions, each: int) -> bool:
    return any(h.r_st <= j - each and h.r_en >= j + each for j in junctions)


def _junction_hits(aligner, core: str, j: int, each: int) -> list:
    """Where the indexed sequence carries the core's junction point j contiguously over `each` bases per side at
    >= MIN_IDENTITY: [(r_st, r_en)] on the indexed sequence."""
    return [(h.r_st, h.r_en) for h in aligner.map(core)
            if h.q_st <= j - each and h.q_en >= j + each and h.mlen / max(h.blen, 1) >= MIN_IDENTITY]


def _shared_arms(probe: str, junctions, linear: str) -> tuple[int, int]:
    """How far the element's own molecule (the integrated form `linear`) matches the circle THROUGH a junction:
    the longest left and right arms over every >= MIN_IDENTITY placement (an array matches at every phase). A read
    escapes the shared window only past these arms; within them the circle and the molecule are the same sequence
    (M70). DEPART_SLACK keeps endpoint jitter at a junction from counting as an arm."""
    al = mappy.Aligner(seq=probe, preset=platform.active().map_preset, extra_flags=MM_F_ALL_CHAINS)
    a_ = b_ = 0
    for h in al.map(linear):
        if h.mlen / max(h.blen, 1) < MIN_IDENTITY:
            continue
        for j in junctions:
            if h.r_st < j - DEPART_SLACK and h.r_en > j + DEPART_SLACK:
                a_, b_ = max(a_, j - h.r_st), max(b_, h.r_en - j)
    return a_, b_


def element(vt: str, contig: str, start: int, end: int, seq, fa, reach: int):
    """(S, flank_left, flank_right, kind) of a record in Finddel's internal coordinates (DEL / REP / DUP start = first
    affected base, INS start = the base before the insertion; VCF POS + 1 and VCF POS), with `reach` bases of host
    flank on each side, so that flank_left + S + flank_right is the element's integrated form: a DEL or DUP is its
    interval of the reference (the host window around it), an INS or REP its complete insert (the carrier haplotype).
    None when the record has no complete sequence."""
    L = fa.get_reference_length(contig)
    if vt in ("DEL", "DUP"):
        return (fa.fetch(contig, start - 1, end), fa.fetch(contig, max(0, start - 1 - reach), start - 1),
                fa.fetch(contig, end, min(L, end + reach)), vt)
    if vt in ("INS", "REP") and seq:
        left_end, right_start = (start, start) if vt == "INS" else (start - 1, end)
        return seq, fa.fetch(contig, max(0, left_end - reach), left_end), fa.fetch(contig, right_start, min(L, right_start + reach)), vt
    return None


def _departures(h, n: int, P: int) -> list:
    """Where a read of length n aligned by hit h leaves a sequence of length P: [(side, coordinate)] for every end with
    >= MAX_OVERHANG unaligned read bases where the sequence goes on for >= MAX_OVERHANG; side L = it leaves at the
    sequence's left (coordinate r_st), R = at its right (r_en). A minus-strand read starts at the sequence's right."""
    if h.strand == 1:
        ends = [(h.q_st, h.r_st, "L", h.r_st), (n - h.q_en, P - h.r_en, "R", h.r_en)]
    else:
        ends = [(h.q_st, P - h.r_en, "R", h.r_en), (n - h.q_en, h.r_st, "L", h.r_st)]
    return [(side, x) for over, room, side, x in ends if over >= MAX_OVERHANG and room >= MAX_OVERHANG]


def _seen_molecules(departures: dict, length: int, min_support: int) -> set:
    """The leaving reads (id -> [(side, probe coordinate)]) that show a linear molecule: >= `min_support` reads that
    leave the circle at the same base of the element (the probe coordinate modulo the element's length, single linkage
    within DEPART_SLACK, the element being circular), whichever way they run: a molecule of whole copies breaks off the
    circle at the element's boundary at both of its ends (stress_circle s2 970550, an IS dimer in a foreign genome: one
    read leaves at base 0 to the left, one at base 0 to the right). A molecule is claimed on the pipeline's standard of
    evidence for any junction; one read that leaves is a chimera or a stray read as often as a molecule
    (cow_bioreactor_1 636_C: 5 reads leave its 55 kb phage circle at 5 different bases, beside 1,856 circle reads).
    The probe starts at element base L - reach (L >= reach) or 0 (S repeated), so x mod L is the element coordinate
    turned by a constant, which keeps circular distances, and one base read at two probe coordinates L apart is one."""
    pts = sorted((x % length, rid) for rid, deps in departures.items() for _, x in deps)
    if not pts:
        return set()
    groups = [[pts[0]]]
    for p_ in pts[1:]:
        (groups[-1].append(p_) if p_[0] - groups[-1][-1][0] <= DEPART_SLACK else groups.append([p_]))
    if len(groups) > 1 and pts[0][0] + length - pts[-1][0] <= DEPART_SLACK:
        groups[0] += groups.pop()                        # the element is circular: its last base touches its first
    out = set()
    for g in groups:
        ids = {rid for _, rid in g}
        if len(ids) >= min_support:
            out |= ids
    return out


def _linear_explained(reads: dict, molecules: list) -> set:
    """The reads (id -> sequence) that some linear molecule contains end to end: an alignment at >= MIN_IDENTITY
    inside one molecule that leaves no read end unaligned by >= MAX_OVERHANG. The molecules are indexed together,
    joined by runs of N that no alignment crosses. The end of a molecule does not excuse an overhang: a molecule seen
    through a read ends where the read ends (636_C: a 23 kb read that stops 719 bp past the junction had "contained"
    1,851 circle reads running on past its end when an overhang at a molecule end was allowed, as on the probe)."""
    molecules = [m for m in molecules if m]
    if not reads or not molecules:
        return set()
    sep = "N" * 200
    bounds, pos = [], 0
    for m in molecules:
        bounds.append((pos, pos + len(m))); pos += len(m) + len(sep)
    al = mappy.Aligner(seq=sep.join(molecules), preset=platform.active().map_preset, extra_flags=MM_F_ALL_CHAINS)
    out = set()
    for rid, s_ in reads.items():
        for h in al.map(s_):
            if h.mlen / max(h.blen, 1) < MIN_IDENTITY:
                continue
            b = next(((a_, z_) for a_, z_ in bounds if a_ <= h.r_st < z_), None)
            if b is None or h.r_en > b[1]:
                continue
            if h.q_st < MAX_OVERHANG and len(s_) - h.q_en < MAX_OVERHANG:
                out.add(rid)
                break
    return out


def _probe_fits(key, probe: str, junctions, ids, get) -> list:
    """[(read, (errors, explained, wrapped, key, departures))] of the reads `ids` that cross a junction of `probe`:
    explained = the read bases the alignment covers (the molecule that explains MORE of a read is the read's
    molecule, M69); wrapped = the alignment spans more than one element length, which only a multimer can (a
    fragment of a monomer circle is never longer than the element); departures = where the read leaves the probe
    (`_departures`), empty for a circle-consistent read."""
    al, P = mappy.Aligner(seq=probe, preset=platform.active().map_preset), len(probe)
    L = junctions[0] if len(junctions) > 1 else None     # the element length, when the probe repeats it
    out = []
    for rid, s_ in get(ids).items():
        n = len(s_)
        best = None
        for h in al.map(s_):
            if h.mlen / max(h.blen, 1) >= MIN_IDENTITY and _crosses(h, junctions, MIN_EACH):
                if best is None or h.mlen > best.mlen:
                    best = h
        if best is None:
            continue
        h = best
        wrapped = L is not None and (h.r_en - h.r_st) > L
        # read start / end against the probe side it faces (a minus-strand read starts at the probe's right)
        out.append((rid, (h.blen - h.mlen, h.q_en - h.q_st, wrapped, key, _departures(h, n, P))))
    return out


_JOB = {}        # the probes, with their reads' sequences, handed to forked workers (test_many with threads > 1)


def _worker_fits(i: int) -> list:
    """One probe in a forked worker: the sequences come from the parent (copy-on-write through the fork), the
    worker never opens the pool FASTA. Until 2026-11-05 every worker opened pool.fa itself, and pysam loads the
    whole .fai into memory: 5.2 GB and 76 s per worker on a 14.6 M-read pool, so 12 workers beside the parent's
    pool index (74 GB) exceeded a 128 GB job, the OOM killer took five workers and multiprocessing.Pool waited
    for their results forever (batch run smoke test, susan_2678_C, 8 h at 1 % CPU)."""
    key, probe, junctions, seqs = _JOB["probes"][i]
    return _probe_fits(key, probe, junctions, list(seqs), lambda rids: {r: seqs[r] for r in rids})


class CircleTester:
    """One per `finddel vcf` run: the pool (finddel/pool.py ReadPool), the reference FASTA (pysam.FastaFile) for the
    host contig, min support. `reach` defaults to the pool's longest read."""

    def __init__(self, pool, fasta, min_support: int = 2, reach: Optional[int] = None, threads: int = 1,
                 scan_assembly: bool = True):
        self.pool = pool
        self.fa = fasta
        self.min_support = min_support
        self.threads = threads
        self.reach = max(reach or pool.length_quantile(1.0), 2 * MIN_EACH)
        self.scan_assembly = scan_assembly    # M71: look for END -> START in the reference's OTHER contigs
        self._host = {}               # contig -> mappy index of the whole host contig (all chains)

    def _host_index(self, contig: str):
        if contig not in self._host:
            self._host[contig] = mappy.Aligner(seq=self.fa.fetch(contig),
                                               preset=platform.active().map_preset, extra_flags=MM_F_ALL_CHAINS)
        return self._host[contig]

    def test(self, seq: str, contig: str, flank_left: str = "", flank_right: str = "", kind: Optional[str] = None,
             region: Optional[tuple] = None) -> Optional[CircleResult]:
        """The circle test of one element (`test_many` with a single item). `region` = the record's (start, end)
        on the host contig (internal 1-based), which lets a host junction inside the record's own window be
        tested instead of gated (M70)."""
        return self.test_many([(0, seq, contig, flank_left, flank_right, kind, region)]).get(0)

    def test_many(self, items) -> dict:
        """The circle test of several elements at once: items = [(key, S, contig, flank_left, flank_right[, kind])] ->
        {key: CircleResult}. flank_left + S + flank_right is the element's integrated form (`element`): the host window
        around a deleted / duplicated interval, the carrier haplotype of an insertion; kind is the record type (DEL /
        DUP / INS / REP; without it an element with flanks is an insertion, one without a deletion). A DUP record's
        own haplotype carries END -> START: reference_junction.

        A read counts for the element(s) it fits best. Copies of one IS family 0.2-1.5 % apart all pass the 0.99 bar,
        so the reads of ONE copy's circle crossed the junction of every sister copy and flagged them all (stress_circle:
        28 IS records of copies that do not circulate, 2026-09-25) - identity was tested, placement was not (the M08 /
        M09 blind spot). Every read is aligned to the probe of every element that recruited it, and it is kept by the
        element(s) where it crosses the junction with the fewest errors (blen - mlen); identical copies tie and keep
        it together, since no read can tell them apart."""
        res, probes, linear_of, length_of, meta = {}, [], {}, {}, {}
        for key, seq, contig, fl, fr, *rest in items:
            kind = (rest[0] if rest else None) or ("INS" if fl or fr else "DEL")
            region = rest[1] if len(rest) > 1 else None            # the record's (start, end) on the host contig
            L = len(seq or "")
            if L == 0:
                continue
            if kind == "DUP":
                res[key] = CircleResult("reference_junction")       # hl S S hr: the record itself carries END -> START
                continue
            c = min(L, CORE)
            core, jc = seq[-c:] + seq[:c], c
            each = min(MIN_EACH, int(0.9 * c))
            linear = fl + seq + fr if (fl or fr) else ""
            if L >= self.reach:
                probe, junctions = seq[-self.reach:] + seq[:self.reach], [self.reach]
            else:
                m = -(-2 * self.reach // L) + 1
                probe, junctions = seq * m, [k * L for k in range(1, m)]
            hh = _junction_hits(self._host_index(contig), core, jc, each)
            if region is not None:
                lo, hi = region[0] - 1 - self.reach, region[1] + self.reach
                outside = [x for x in hh if not (lo <= x[0] and x[1] <= hi)]
            else:
                outside = hh              # without the record's coordinates a host junction gates as before
            if outside:
                # the host carries END -> START AWAY from the record (a tandem array or dimer elsewhere): its reads
                # are no molecule the containment test knows, so the junction stays untestable
                res[key] = CircleResult("reference_junction")
                continue
            shared = bool(hh) or (kind in ("INS", "REP") and bool(linear) and bool(_junction_hits(
                mappy.Aligner(seq=linear,
                              preset=platform.active().map_preset, extra_flags=MM_F_ALL_CHAINS), core, jc, each)))
            if shared:
                # M70: END -> START inside the record's OWN molecule (a DR-flanked interval, a dimer insert, the
                # unit of an array the record sits in). M58's containment judges every read against that molecule,
                # so the junction is untestable only when no pool read can OUTRUN the shared window: past its
                # nearer arm by the anchor plus the overhang that breaks containment.
                a_, b_ = _shared_arms(probe, junctions, linear) if linear else (self.reach, self.reach)
                if min(a_, b_) + each + MAX_OVERHANG > self.reach:
                    res[key] = CircleResult("reference_junction")
                    continue
            linear_of[key] = linear
            length_of[key] = L
            meta[key] = (core, jc, each, contig)
            probes.append((key, probe, junctions, [rid for rid, _ in self.pool.recruit(core, min_match=min(MIN_EACH, c))]))
        asm = self._assembly_junctions(meta) if self.scan_assembly and meta else {}
        fits = {}                         # read -> [(errors, explained, wrapped, key, departures)]
        # every probe is aligned on its own (a worker process each with --threads; the merge below does not depend
        # on the order), reads fetched from the pool FASTA by the process that aligns them
        if self.threads > 1 and len(probes) > 1:
            # the parent fetches every probe's reads once (it holds the pool handle); the workers only align. A worker
            # that dies (OOM kill) breaks the executor and the stage fails with the cause named, instead of the
            # silent hang of multiprocessing.Pool, whose lost tasks are never resubmitted.
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            from concurrent.futures.process import BrokenProcessPool
            _JOB.clear()
            _JOB["probes"] = [(key, probe, junctions, self.pool.get(ids)) for key, probe, junctions, ids in probes]
            try:
                with ProcessPoolExecutor(min(self.threads, len(probes)), mp_context=multiprocessing.get_context("fork")) as ex:
                    for part in ex.map(_worker_fits, range(len(probes))):
                        for rid, fit in part:
                            fits.setdefault(rid, []).append(fit)
            except BrokenProcessPool as e:
                raise RuntimeError(f"circle test: a worker process died ({len(probes)} probes, {self.threads} threads): "
                                   f"killed by the OOM killer under the job's memory limit? {e}") from e
            finally:
                _JOB.clear()
        else:
            for key, probe, junctions, ids in probes:
                for rid, fit in _probe_fits(key, probe, junctions, ids, self.pool.get):
                    fits.setdefault(rid, []).append(fit)
        circ = {key: [] for key, *_ in probes}            # circle-consistent read -> wrapped?
        other = {key: {} for key, *_ in probes}           # leaving read -> where it leaves
        for rid, fl_ in fits.items():
            # M69: the molecule that explains MORE of the read is the read's molecule; errors break ties between
            # equal explanations (an internally deleted sister copy explains only the junction window of a full
            # element's read with fewer ABSOLUTE errors and stole the read before; identical copies still tie)
            top = min((-sp, e) for e, sp, _, _, _ in fl_)
            for e, sp, w, key, dep in fl_:
                if (-sp, e) == top:
                    if dep:
                        other[key][rid] = dep
                    else:
                        circ[key].append((rid, w))
        for key, *_ in probes:
            # M58: a circle read that the integrated form or a linear molecule seen by the leaving reads contains end
            # to end as well proves nothing (module docstring)
            lin = set()
            if circ[key]:
                seen = _seen_molecules(other[key], length_of[key], self.min_support)
                mols = [linear_of.get(key, "")] + list(self.pool.get(sorted(seen)).values())
                lin = _linear_explained(self.pool.get([r for r, _ in circ[key]]), mols)
            kept = sorted(r for r, _ in circ[key] if r not in lin)
            wrapped = sum(1 for r, w in circ[key] if w and r not in lin)
            k = len(kept)
            status = "circular" if k >= self.min_support else ("below_support" if k else "none")
            res[key] = CircleResult(status, k, len(other[key]), kept[:5], len(lin), wrapped, asm.get(key, []))
        return res

    def _assembly_junctions(self, meta: dict) -> dict:
        """M71 (run2 2026-09-25: 5 of 40 CIRCULAR junctions sat in another chromosome, found only by the manual
        assembly check): the probed elements' junction cores are the index and the reference's OTHER contigs
        stream through it; a contig that carries an element's END -> START contiguously (`_junction_hits`
        criterion, roles swapped) is named in CIRC_ASM. Information only: an assembled circular contig OF the free
        circle carries the junction too (cow_bioreactor_1 636_C), so no verdict moves on this evidence.
        meta = {key: (core, jc, each, host contig)}."""
        import tempfile
        if len(self.fa.references) < 2:
            return {}
        names, out = {}, {}
        with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as fh:
            for i, (key, (core, jc, each, host)) in enumerate(meta.items()):
                names[f"k{i}"] = (key, jc, each, host)
                fh.write(f">k{i}\n{core}\n")
            path = fh.name
        try:
            al = mappy.Aligner(path, preset=platform.active().map_preset, extra_flags=MM_F_ALL_CHAINS)
            for ctg in self.fa.references:
                if self.fa.get_reference_length(ctg) < 2 * MIN_EACH:
                    continue
                seq = self.fa.fetch(ctg)
                for h in al.map(seq):                     # target = a core, query = the contig
                    key, jc, each, host = names[h.ctg]
                    if ctg == host:                       # the host contig is the existing gate's job
                        continue
                    if h.r_st <= jc - each and h.r_en >= jc + each and h.mlen / max(h.blen, 1) >= MIN_IDENTITY:
                        hits = out.setdefault(key, [])
                        if len(hits) < 3:
                            hits.append(f"{ctg}:{h.q_st + 1}")
        finally:
            os.unlink(path)
        return out


CIRC_TAGS = ("CIRCULAR", "CIRC_STATUS", "CIRC_READS", "CIRC_OTHER", "CIRC_LINEAR", "CIRC_WRAPPED", "CIRC_EXAMPLES", "CIRC_ASM")


def _record_element(f: list, fa, reach: int):
    """(contig, S, flank_left, flank_right, kind) of a VCF record's fields, or None: DEL / DUP the reference
    [POS+1, END], INS / REP the ALT after the anchor base (a symbolic or LOWER_BOUND record has no complete sequence)."""
    d = dict(kv.split("=", 1) if "=" in kv else (kv, "1") for kv in f[7].split(";") if kv)
    vt, pos = d.get("SVTYPE", ""), int(f[1])
    if vt not in ("DEL", "DUP", "INS", "REP"):
        return None
    lower = "LOWER_BOUND" in d or "LOWER_BOUND" in f[6].split(";")
    seq = f[4][1:] if vt in ("INS", "REP") and not lower and not f[4].startswith("<") and "," not in f[4] else None
    st, en = (pos if vt == "INS" else pos + 1), int(d.get("END", pos))
    el = element(vt, f[0], st, en, seq, fa, reach)
    return (f[0], *el, (st, en)) if el else None


def core_of(seq: str) -> str:
    """The junction core of element S: up to CORE bases of its end followed by as many of its start."""
    c = min(len(seq), CORE)
    return seq[-c:] + seq[:c]


def annotate_vcf(vcf_in: str, vcf_out: str, tester: CircleTester) -> dict:
    """One VCF (`annotate_vcfs` with a single pair)."""
    return annotate_vcfs([(vcf_in, vcf_out)], tester)


def annotate_vcfs(pairs, tester: CircleTester) -> dict:
    """The circle test on finished Finddel VCFs of one sample (runs whose read pool was deleted, e.g. run2): each
    record's element from its own fields (`_record_element`, the rule of `finddel vcf`), every element of every VCF
    tested together (`CircleTester.test_many`: a read counts for the element it fits best). Existing CIRC fields are
    replaced, so a rerun is idempotent; an output may be its input. pairs = [(vcf_in, vcf_out)]. Returns {status: n}."""
    heads, bodies, items = [], [], []
    for j, (vin, _) in enumerate(pairs):
        head, body = [], []
        for line in open(vin):
            (head if line.startswith("#") else body).append(line.rstrip("\n"))
        head = [h for h in head if not any(h.startswith(f"##INFO=<ID={t},") for t in CIRC_TAGS)]
        at = next((i for i, h in enumerate(head) if h.startswith("##FORMAT") or h.startswith("#CHROM")), len(head))
        head[at:at] = HEADER
        rows = []
        for i, line in enumerate(body):
            f = line.split("\t")
            f[7] = ";".join(kv for kv in f[7].split(";") if kv and kv.split("=")[0] not in CIRC_TAGS)
            el = _record_element(f, tester.fa, tester.reach)
            if el:
                items.append(((j, i), el[1], el[0], el[2], el[3], el[4], el[5]))
            rows.append(f)
        heads.append(head); bodies.append(rows)
    res = tester.test_many(items)
    counts = {}
    for (j, i), r in res.items():
        bodies[j][i][7] = ";".join([bodies[j][i][7]] + r.info())
        counts[r.status] = counts.get(r.status, 0) + 1
    for (_, vout), head, rows in zip(pairs, heads, bodies):
        tmp = vout + ".tmp"
        with open(tmp, "w") as fh:
            fh.write("\n".join(head + ["\t".join(f) for f in rows]) + "\n")
        os.replace(tmp, vout)
    return counts


def candidate_pool(vcfs: list, fa, reads: str, workdir: str, threads: int = 8):
    """A read pool holding every read of `reads` that may carry the junction of a testable record of `vcfs`, built
    without indexing the whole sample (run2: 5-15 GB of reads per sample, pools deleted): the records' junction
    cores are the index, the reads the queries (minimap2 map-hifi, one pass), and a read with a primary alignment to
    any core is a candidate. `CircleTester.test` recruits from this pool exactly as from the full one (the same
    pool.recruit criterion on a superset of the reads it would return) and aligns them to the probe as always."""
    import subprocess
    from .pool import ReadPool, pool_seq
    os.makedirs(workdir, exist_ok=True)
    cores = {}
    for v in vcfs:
        for line in open(v):
            if line.startswith("#"):
                continue
            el = _record_element(line.rstrip("\n").split("\t"), fa, 0)
            if el:
                cores[f"core{len(cores)}"] = core_of(el[1])
    cand = os.path.join(workdir, "candidates.fa")
    n = 0
    with open(cand, "w") as out:
        if cores:
            cfa = os.path.join(workdir, "cores.fa")
            with open(cfa, "w") as fh:
                fh.write("".join(f">{k}\n{s}\n" for k, s in cores.items()))
            preset = platform.active().map_preset
            proc = subprocess.Popen(["minimap2", "-x", preset, "-a", "--secondary=no", "-t", str(threads), cfa, reads],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1 << 20)
            seen = set()
            for line in proc.stdout:
                if line[0] == "@":
                    continue
                f = line.split("\t", 11)                     # f[10] = QUAL (field 11), f[11] the optional tags
                if int(f[1]) & 0x904 or f[0] in seen:        # unmapped, secondary, supplementary
                    continue
                seen.add(f[0]); n += 1
                # SEQ and QUAL of a SAM record are both in the mapped orientation (a reverse-strand read is stored
                # reverse-complemented and its qualities reversed), so the mask follows the bases as written; on a
                # platform with `confident_q` the bases of Phred < it are written in lower case (pool.pool_seq)
                qual = f[10].strip()
                out.write(f">{f[0]}\n{pool_seq(f[9], None if qual == '*' else qual)}\n")
            if proc.wait() != 0:
                raise RuntimeError(f"minimap2 failed on {reads}")
    if n == 0:
        with open(cand, "a") as out:           # an empty FASTA cannot be indexed: one placeholder read
            out.write(">no_candidate\nN\n")
    return ReadPool(cand, n_threads=threads), len(cores), n
