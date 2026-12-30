"""Seed-extension assembly of mobile elements (`finddel seed-extend`, shuai 2026-11-15).

A seed is any sequence expected inside an element nobody has assembled: a CRISPR spacer (its protospacer lies on the
phage or plasmid the spacer was taken from), a marker gene, a read. The reads that carry the seed are the start of a
walk through the sample's raw reads; the walk ends when it has gone round a circle, when it arrives in an assembled
contig, or when the reads end. Nothing here is a new assembler: the walk is `extend.extend_insertion`.

Why the breakpoint walker is a seed walker. `extend_insertion` extends an R seed rightwards and an L seed leftwards
until the two walks meet (`bridge.bridge_tails`). Cut a seed read S at a point `mid` and give it S[mid:] as the R seed
and S[:mid] as the L seed: the R walk leaves S on its right, the L walk on its left, and on a circle they meet on the
far side. The joined sequence is S[mid:] + the rest of the circle + S[:mid], exactly one turn, and the junction
END -> START of that sequence is the uncut read S itself. The high-copy brake needs the molecule's own depth, which
for a breakpoint is the carrier depth plus `element_circle_depth` (M56); with these seeds `element_circle_depth`
counts the reads across `mid`, i.e. the depth of the element at its seed, with no reference involved.

What is new here, and only this:
- seeds -> seed reads without all-against-all alignment: short seeds (a spacer is ~30 nt, below any minimizer) by one
  exact scan of the pool for all seeds at once; reads that share a seed form a component (a scheduling unit only);
- seeds and seed reads the reference already holds are not walked (`Reference`); a walk that arrives in a contig
  longer than the walk budget (a chromosome) stops there (`extend.walk_off` on any contig);
- a seed crossed by fewer than `min_support` reads is not walked (most protospacer reads of a metagenome are
  single reads of rare elements: hotspring_1, 155 of 557 walks grew at all);
- after every element the reads it explains are found once (`census`): they absorb the seed reads that lie on it
  (no second walk for the same element), give its read depth, and name its junctions, the places where >= min
  support reads leave it into one other context. Two junctions at one point of a circle, one entering and one
  leaving, are the integrated copy: host flank + element opened at the att core + host flank.

Coordinates in every table are 1-based closed.
"""
from __future__ import annotations

import csv
import os
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import mappy
import numpy as np
import pysam

from . import platform
from .bridge import bridge_tails
from .extend import _junction_reads, extend_insertion, polish_assembled, recruit_matching, revcomp, walk_off
from .pool import _same_context, overlap_is_shared

SHORT_SEED = 500      # a seed below this is searched exactly (no minimizer index seeds a spacer)
MIN_SHORT = 20        # the shortest seed that names a place
KMER = 16             # lookup word of the exact search
CHUNK = 5             # rounds per call of extend_insertion; the driver's tests run between calls
TIP = 5000            # the walk's tip (extend's tip_len; walk_off's window)
JOIN_TIP = 2000       # bases of a tip that must lie in a finished element for the walk to have run into it
MIN_READ = 2000       # a starting read is cut in two seeds of >= 1 kb each
START_TRIES = 3       # starting reads of a component that are asked for their depth before it is called low
LEAVE = 200           # unaligned bases at a read end = the read leaves the element there
ALN_MIN = 500         # aligned bases a read needs on the element (the anchor standard)
SLACK = 50            # read-end noise; junction positions within this are one junction
CORE_MAX = 500        # the longest att core / target-site duplication between an entering and a leaving junction
FLANK = 10000         # bases of the other context a junction is extended by
WINDOW = 100000       # host window around a seed in a chromosome


def _say(log, msg: str) -> None:
    (log or (lambda m: print(m, file=sys.stderr)))(msg)


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Seed:
    id: str
    seq: str
    group: str = ""


@dataclass
class Hit:
    """A seed on a sequence (a read or a contig): 0-based half-open on that sequence."""
    seed: str
    name: str
    start: int
    end: int
    strand: str


@dataclass
class Site:
    """A place of the reference that holds seeds (not walked)."""
    contig: str
    start: int                     # 1-based closed span of the seed hits
    end: int
    contig_len: int
    seeds: set = field(default_factory=set)
    reads: set = field(default_factory=set)        # seed reads placed here (step 3)
    boundary: str = "unresolved"   # contig / contig_fragment / record / provirus / unresolved
    element_start: Optional[int] = None
    element_end: Optional[int] = None
    records: list = field(default_factory=list)
    hits: list = field(default_factory=list)       # (seed, start, end, strand) of the exact seed copies, 1-based closed
    insert: str = ""               # the inserted sequence of an INS / REP record that holds the seeds (hits are on it)
    id: str = ""


@dataclass
class Junction:
    """>= min support reads leave the element at `pos` into one other context."""
    element: str
    pos: int                       # R: the last element base before the reads leave; L: the first after they enter
    side: str                      # R = the reads go on to the right of pos; L = they come in from the left of pos
    reads: list
    kind: str                      # external (another sequence) / internal (the reads land elsewhere on the element)
    lands: str = ""                # internal: where on the element the other context continues
    context: str = ""              # the other context, element orientation (R: after pos; L: before pos)
    host: str = ""                 # external: contig:pos of the reference the context arrives in


@dataclass
class Element:
    id: str
    seq: str
    topology: str                  # circular / linear
    stop_r: str = ""
    stop_l: str = ""
    rounds: int = 0
    start_read: str = ""
    seed_depth: int = 0
    seeds: set = field(default_factory=set)
    seed_reads: set = field(default_factory=set)
    closure_reads: Optional[int] = None
    id_median: Optional[float] = None
    id_min: Optional[float] = None
    min_depth: int = 0
    median_depth: int = 0
    n_reads: int = 0
    junctions: list = field(default_factory=list)
    forms: list = field(default_factory=list)      # (name, kind, sequence, note)
    boundary: str = ""
    host_site: str = ""
    circ_status: str = ""
    circ_reads: Optional[int] = None
    note: str = ""
    recruited: dict = field(default_factory=dict)
    sv_class: str = ""
    records: list = field(default_factory=list)    # InDel records at the reference positions the element arrives at
    caveat: str = ""               # what the reads leave open (never a gate: the element stands as assembled)
    assembly: dict = field(default_factory=dict)   # what the assembly holds of it already (`Reference.held`; a report)


# ---------------------------------------------------------------------------------------------------------------
# seeds on sequences
# ---------------------------------------------------------------------------------------------------------------
def read_seeds(fasta: str, groups_tsv: Optional[str] = None) -> list:
    groups = {}
    if groups_tsv:
        with open(groups_tsv) as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) >= 2 and p[0] != "seed":
                    groups[p[0]] = p[1]
    out = []
    with pysam.FastxFile(fasta) as fx:
        for r in fx:
            out.append(Seed(r.name, r.sequence.upper(), groups.get(r.name, "")))
    return out


def low_complexity(seq: str, max_period: int = 6, share: float = 0.85) -> int:
    """The period (1..max_period) of a seed that is a tandem repeat of a short unit, else 0. Such a seed names no
    place: CACACA... matches every CA microsatellite of every genome (hotspring_2, 2026-11-15: 12 "spacers" of this
    kind, from tandem repeats read as CRISPR arrays, brought in 572 unrelated reads, 323 of them "not in the
    assembly"). A sequence has period p when >= `share` of its bases equal the base p positions on."""
    n = len(seq)
    for p_ in range(1, max_period + 1):
        if n > p_ and sum(1 for i in range(n - p_) if seq[i] == seq[i + p_]) >= share * (n - p_):
            return p_
    return 0


def _word_table(seeds: list) -> tuple:
    """first word -> [(pattern, seed id, strand)] for both strands of every short seed."""
    k = min([KMER] + [len(s.seq) for s in seeds])
    table: dict = {}
    for s in seeds:
        for strand, pat in (("+", s.seq), ("-", revcomp(s.seq))):
            table.setdefault(pat[:k], []).append((pat, s.id, strand))
    return k, table


def locate(name: str, seq: str, k: int, table: dict, keep: Optional[Callable] = None) -> list:
    """Every exact copy of a short seed in `seq` (either strand). `keep(name, seq, start, end, seed)`: the caller's
    veto on a copy (a spacer inside a CRISPR array is the spacer itself, not its target)."""
    out = []
    for i in range(len(seq) - k + 1):
        cands = table.get(seq[i:i + k])
        if cands:
            for pat, sid, strand in cands:
                if seq.startswith(pat, i) and (keep is None or keep(name, seq, i, i + len(pat), sid)):
                    out.append(Hit(sid, name, i, i + len(pat), strand))
    return out


def _pieces(path: str, n: int) -> list:
    """(offset, length) of n pieces of a one-line FASTA that begin at record starts (from its .fai)."""
    size = os.path.getsize(path)
    if n <= 1 or size < (1 << 26):
        return [(0, size)]
    if not os.path.exists(path + ".fai"):
        pysam.faidx(path)
    starts = []
    with open(path + ".fai") as fh:
        for line in fh:
            f = line.split("\t")
            starts.append(int(f[2]) - len(f[0]) - 2)          # ">name\n" before the sequence
    cuts, k = [0], 1
    for st in starts:
        if k < n and st >= k * size / n:
            cuts.append(st); k += 1
    cuts.append(size)
    return [(cuts[i], cuts[i + 1] - cuts[i]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]


def _grep_one_line_fasta(path: str, patterns: str, threads: int = 1) -> list:
    """(name, sequence) of every record of a ONE-LINE-per-sequence FASTA (">name" lines without a description) that
    holds a pattern: grep -F, one pass for all patterns, the file read in `threads` pieces at once (a 20 GB pool
    took 19 min in one piece: the search is the file's read time)."""
    import shlex
    from concurrent.futures import ThreadPoolExecutor
    env = dict(os.environ, LC_ALL="C")
    # a pool FASTA of a platform with `confident_q` marks its unconfident bases in lower case (pool.pool_seq): the
    # exact search is then case-blind; the caller upper-cases the lines it gets
    fold = "-i " if platform.active().confident_q else ""

    def one(piece):
        off, ln = piece
        cmd = (f"tail -c +{off + 1} {shlex.quote(path)} | head -c {ln} | "
               f"grep -B1 --no-group-separator {fold}-F -f {shlex.quote(patterns)}")
        proc = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, text=True, env=env)
        out, name = [], None
        for line in proc.stdout:
            if line.startswith(">"):
                name = line[1:].split()[0]
            elif name is not None:
                out.append((name, line.rstrip("\n")))
                name = None
        proc.wait()
        return out
    pieces = _pieces(path, threads)
    with ThreadPoolExecutor(max(1, len(pieces))) as ex:
        return [rec for part in ex.map(one, pieces) for rec in part]


def one_line_fasta(fasta: str, workdir: str) -> str:
    """An upper-case copy of `fasta` with one line per sequence (the exact search reads lines), cached in `workdir`."""
    out = os.path.join(workdir, os.path.basename(fasta) + ".oneline.fa")
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(fasta):
        return out
    with open(out + ".tmp", "w") as fh, pysam.FastxFile(fasta) as fx:
        for r in fx:
            fh.write(f">{r.name}\n{r.sequence.upper()}\n")
    os.replace(out + ".tmp", out)
    if os.path.exists(out + ".fai"):
        os.remove(out + ".fai")
    return out


def scan_short(seeds: list, source, workdir: str, keep: Optional[Callable] = None, tag: str = "scan",
               threads: int = 1) -> dict:
    """name -> [Hit] of the short seeds in `source`: a one-line FASTA path (grep, then the exact positions) or a
    dict name -> sequence (unit tests, small sets)."""
    if not seeds:
        return {}
    k, table = _word_table(seeds)
    if isinstance(source, dict):
        records = source.items()
    else:
        pat = os.path.join(workdir, f"{tag}.patterns")
        with open(pat, "w") as fh:
            for cands in table.values():
                for p, _, _ in cands:
                    fh.write(p + "\n")
        records = _grep_one_line_fasta(source, pat, threads)
    out = {}
    for name, seq in records:
        hits = locate(name, seq.upper(), k, table, keep)
        if hits:
            out[name] = hits
    return out


def long_seed_reads(seed: Seed, pool, min_identity: float) -> dict:
    """read -> [Hit] of a seed >= SHORT_SEED: the reads that align to it (recruited through the pool's index)."""
    reads = recruit_matching(pool, seed.seq, min_identity=min_identity, min_match=min(1000, int(0.9 * len(seed.seq)))) \
        if hasattr(pool, "recruit") else dict(pool)
    al = mappy.Aligner(seq=seed.seq, preset=platform.active().map_preset)
    out = {}
    for rid, s in reads.items():
        best = None
        for h in al.map(s):
            if h.mlen / max(h.blen, 1) >= min_identity and h.mlen >= min(ALN_MIN, int(0.9 * len(seed.seq))):
                if best is None or h.mlen > best.mlen:
                    best = h
        if best is not None:
            out[rid] = [Hit(seed.id, rid, best.q_st, best.q_en, "+" if best.strand == 1 else "-")]
    return out


# ---------------------------------------------------------------------------------------------------------------
# the reference: what is assembled already, and where a walk arrives
# ---------------------------------------------------------------------------------------------------------------
class Reference:
    """The sample's assembly (or the host genomes). Two questions with two different standards:
    is this sequence in the assembly AT ALL (a seed read on any of nine strain contigs of one phage is assembled;
    MAPQ is no criterion), and where does a walk's tip arrive (`walk_off`: a placed chain; else any placement)."""

    def __init__(self, fasta: str, max_len: int, circular_re: str = r"(_C|\d+c)$"):
        from .pair import RefIndex
        self.fasta = fasta
        self.max_len = max_len
        self.ref = RefIndex(fasta, repeat_check=False)      # no all-chains index: an arrival is asked by existence too
        self.fa = pysam.FastaFile(fasta)
        self.lengths = dict(zip(self.fa.references, self.fa.lengths))
        self._circ = re.compile(circular_re)

    def circular(self, contig: str) -> bool:
        return bool(self._circ.search(contig))

    def chromosome(self, contig: str) -> bool:
        """A contig longer than a walk may become is not an element: an element there is integrated."""
        return self.lengths[contig] > self.max_len

    def placed(self, seq: str, min_identity: float, cover: float = 0.9):
        """(contig, start, end, strand) of the best placement that holds >= `cover` of `seq`, or None."""
        best = None
        for h in self.ref.idx.map(seq):
            if h.mlen / max(h.blen, 1) >= min_identity and h.q_en - h.q_st >= cover * len(seq):
                if best is None or h.mlen > best.mlen:
                    best = h
        if best is None:
            return None
        return best.ctg, best.r_st + 1, best.r_en, "+" if best.strand == 1 else "-"

    def held(self, seq: str, min_identity: float) -> dict:
        """What does the assembly hold of an assembled element already? A report, never a gate. A seed no contig
        holds says only that the VERSION with the seed is not assembled: `arrival` stops a walk in a chromosome and
        lets it through every contig within the budget, so a walk that starts on a read variant re-assembles the
        strain of a contig the assembly has (hotspring_2 el0019, 39,839 bp, is the circular contig 10272_C, 39,843
        bp, at 0.997). The element is aligned to the assembly with the asm20 index (a relative at 0.90 is seen,
        which map-hifi would miss); alignments of >= ALN_MIN query bases count.
        -> cover: fraction of the element in any alignment; cover_strain: in alignments at >= `min_identity` (the
        identity at which a read is the element's own); contigs: contigs with an alignment; and the contig that
        holds most of it: contig, contig_len, contig_cover (fraction of the element), contig_identity
        (matches / alignment columns over its alignments)."""
        def covered(ivs):
            tot, end = 0, 0
            for a_, b_ in sorted(ivs):
                if b_ > end:
                    tot += b_ - max(a_, end)
                    end = b_
            return tot
        per: dict = {}
        every, strain = [], []
        for h in self.ref.scan_idx.map(seq):
            if h.q_en - h.q_st < ALN_MIN:
                continue
            every.append((h.q_st, h.q_en))
            if h.mlen / max(h.blen, 1) >= min_identity:
                strain.append((h.q_st, h.q_en))
            p = per.setdefault(h.ctg, [[], 0, 0])
            p[0].append((h.q_st, h.q_en))
            p[1] += h.mlen
            p[2] += h.blen
        L = max(len(seq), 1)
        out = dict(cover=round(covered(every) / L, 3), cover_strain=round(covered(strain) / L, 3), contigs=len(per),
                   contig="", contig_len="", contig_cover="", contig_identity="")
        if per:
            best = max(per, key=lambda c: (covered(per[c][0]), per[c][1]))
            out.update(contig=best, contig_len=self.lengths[best], contig_cover=round(covered(per[best][0]) / L, 3),
                       contig_identity=round(per[best][1] / max(per[best][2], 1), 4))
        return out

    def arrival(self, walk: str, side: str, min_identity: float, grown: int = 0):
        """Has the walk's tip arrived in a chromosome? -> (novel bases of the walk, 'contig:pos') or None. A contig
        no longer than the budget is an element or a fragment of one: the walk goes through it. Only the part of the
        walk grown since the last test (`grown`) plus two tips is mapped: the rest was tested then (the whole walk
        every time is quadratic in its length)."""
        if len(walk) < TIP:
            return None
        n = min(len(walk), max(grown, 0) + 2 * TIP)
        region = walk[-n:] if side == "R" else walk[:n]
        hit = walk_off(region, side, self.ref, None, tip_len=TIP)
        if hit is not None and self.chromosome(hit[1]):
            novel, ctg, pos, _far, strand = hit
            return len(walk) - len(region) + novel, f"{ctg}:{pos}" + ("" if strand == "+" else "(-)")
        best = None
        for h in self.ref.idx.map(region):
            if not self.chromosome(h.ctg) or h.mlen / max(h.blen, 1) < min_identity or h.q_en - h.q_st < 0.9 * TIP:
                continue
            reaches = h.q_en >= len(region) - LEAVE if side == "R" else h.q_st <= LEAVE
            if reaches and (best is None or h.mlen > best.mlen):
                best = h
        if best is None:
            return None
        if side == "R":
            novel = len(walk) - (len(region) - best.q_st)
            pos = best.r_st + 1 if best.strand == 1 else best.r_en
        else:
            novel = len(walk) - best.q_en
            pos = best.r_en if best.strand == 1 else best.r_st + 1
        return max(novel, 0), f"{best.ctg}:{pos}" + ("" if best.strand == 1 else "(-)") + "~"


def read_vcf_records(paths) -> dict:
    """contig -> [(start, end, id, svtype)] of the Finddel records (1-based closed; an INS is its POS)."""
    out: dict = {}
    for path in paths or ():
        with open(path) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.rstrip("\n").split("\t")
                if len(f) < 8:
                    continue
                info = dict(x.split("=", 1) for x in f[7].split(";") if "=" in x)
                pos = int(f[1])
                end = int(info.get("END", pos))
                out.setdefault(f[0], []).append((pos, max(end, pos), f[2], info.get("SVTYPE", "")))
    return out


def read_vcf_inserts(paths, min_len: int = 200) -> dict:
    """'contig|record id' -> (contig, pos, inserted sequence, record id) of the INS / REP records whose ALT is written
    out. The sequence of a polymorphic element the reference lacks is in no contig: it is in the record. The key
    carries the contig: every genome's VCF numbers its records from 1 (madison_200702a: 18 VCFs, 18 records named
    findel_INS_3; keyed by the id alone, the 45.9 kb prophage of one genome was replaced by another genome's
    insertion and its 89 spacers were walked instead of read off the record)."""
    out = {}
    for path in paths or ():
        with open(path) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.rstrip("\n").split("\t")
                if len(f) >= 8 and len(f[4]) > min_len and re.fullmatch(r"[ACGTNacgtn]+", f[4]):
                    out[f"{f[0]}|{f[2]}"] = (f[0], int(f[1]), f[4][1:].upper(), f[2])
    return out


def records_near(records: dict, contig: str, pos: int, slack: int = 200) -> list:
    """Ids of the InDel records with a breakpoint within `slack` of contig:pos (where a walk arrived in the
    reference: the junction of an element the reference lacks is an INS / BND record there)."""
    return [r[2] for r in records.get(contig, ()) if abs(r[0] - pos) <= slack or abs(r[1] - pos) <= slack]


def covering_record(records: dict, contig: str, start: int, end: int):
    """The shortest InDel record whose reference interval holds [start, end], or None. A record without an interval
    (an INS: its sequence is not in the reference) covers nothing; a seed in the reference is never inside it."""
    cover = [r for r in records.get(contig, ()) if r[0] <= start and r[1] >= end and r[1] > r[0]]
    return min(cover, key=lambda r: r[1] - r[0]) if cover else None


def place_site(sites: dict, ref: Reference, records: dict, contig: str, start: int, end: int) -> Site:
    """The site of a seed (or seed read) the reference holds: whose element is it?

    A contig within the walk budget is the element (circular) or a fragment of it (linear): one site per contig. In
    a chromosome the element is the InDel record that covers the seed (a polymorphic element: Finddel has both of its
    forms): one site per record. A seed no record covers is unresolved until a provirus interval is found; such
    seeds within WINDOW of each other are reported as one location (a location, not an element)."""
    if not ref.chromosome(contig):
        for s in sites.get(contig, []):
            if s.insert:
                continue
            s.start, s.end = min(s.start, start), max(s.end, end)
            return s
        s = Site(contig, start, end, ref.lengths[contig], boundary="contig" if ref.circular(contig) else "contig_fragment",
                 element_start=1, element_end=ref.lengths[contig])
    else:
        rec = covering_record(records, contig, start, end)
        for s in sites.get(contig, []):
            if s.insert:
                continue
            same = (s.records == [rec[2]]) if rec is not None else \
                (s.boundary == "unresolved" and start <= s.end + WINDOW and end >= s.start - WINDOW)
            if same:
                s.start, s.end = min(s.start, start), max(s.end, end)
                return s
        s = Site(contig, start, end, ref.lengths[contig])
        if rec is not None:
            s.boundary, s.element_start, s.element_end, s.records = "record", rec[0], rec[1], [rec[2]]
    sites.setdefault(contig, []).append(s)
    return s


# ---------------------------------------------------------------------------------------------------------------
# the walk
# ---------------------------------------------------------------------------------------------------------------
def seed_depth(S: str, mid: int, pool, min_identity: float) -> int:
    """Reads of the pool across the point where S is cut (S itself included): the element's depth at its seed."""
    n = _junction_reads(pool, S[:mid][-2000:], S[mid:][:2000], min_identity=min_identity)
    return n or 0


def _parse_status(status: str, one: Optional[str]) -> dict:
    if one:
        return {one: status}
    if "(" in status:
        return {part[-2]: part[:-3] for part in status.split("+")}
    return {"R": status, "L": status}


class Finished:
    """The elements assembled so far: has a walk run into one of them? One small index per element (rebuilt only
    for an element that changed)."""

    def __init__(self, workdir: str):
        self.elements: dict = {}
        self._idx: dict = {}

    def add(self, el: Element) -> None:
        self.elements[el.id] = el
        self._idx[el.id] = mappy.Aligner(seq=el.seq,
                                         preset=platform.active().map_preset) if len(el.seq) >= 200 else None

    def remove(self, eid: str) -> None:
        self.elements.pop(eid, None)
        self._idx.pop(eid, None)

    def entered(self, walk: str, side: str, min_identity: float):
        """(element id, strand) when the last JOIN_TIP bases of the walk lie inside a finished element."""
        if not self._idx or len(walk) < JOIN_TIP:
            return None
        tip = walk[-JOIN_TIP:] if side == "R" else walk[:JOIN_TIP]
        best = None
        for eid, idx in self._idx.items():
            for h in idx.map(tip) if idx is not None else ():
                if h.mlen / max(h.blen, 1) >= min_identity and h.q_en - h.q_st >= 0.9 * JOIN_TIP:
                    if best is None or h.mlen > best[1].mlen:
                        best = (eid, h)
        return None if best is None else (best[0], "+" if best[1].strand == 1 else "-")


def walk(seed_r: str, seed_l: str, pool, depth: int, *, adjacent: bool = True, min_identity: float = 0.99,
         max_len: int = 200000, ref: Optional[Reference] = None, finished: Optional[Finished] = None,
         max_rounds: int = 400) -> dict:
    """Both walks of one seed: `seed_r` is extended rightwards, `seed_l` leftwards. `adjacent`: the two are one read
    cut in two (seed_l + seed_r is the read), the normal case; False for the two ends of a contig (`--close-contigs`),
    where no read crosses from seed_l to seed_r and the brake's depth is `depth` as given.
    Returns dict(seq, seed_r, seed_l, topology, stop_r, stop_l, rounds, meet, recruited, joins); `seq` is the circle
    (one turn from seed_r's first base) or, linear, seed_l + seed_r.

    `extend_insertion` is called CHUNK rounds at a time. A side it stops by itself (no_growth, shared_sequence) is
    asked again in the next call and stops again (its rule is a function of the tip); a side THIS driver stops - the
    tip has arrived in a chromosome, or has run into a finished element - is not walked again, and the other side
    continues alone (`one_sided`). A walk whose side arrived in a chromosome is not a free circle."""
    hard = {"R": None, "L": None}
    soft = {"R": None, "L": None}
    joins, recruited, rounds, meet = {}, {}, 0, None
    indexed = hasattr(pool, "recruit")
    while rounds < max_rounds and not (hard["R"] and hard["L"]):
        one = None if not (hard["R"] or hard["L"]) else ("L" if hard["R"] else "R")
        before = len(seed_r) + len(seed_l)
        was = {"R": len(seed_r), "L": len(seed_l)}
        if one is None:
            # the brake's depth: extend adds element_circle_depth = the reads across `mid` (module docstring)
            res = extend_insertion(seed_r, seed_l, pool, ref=None, min_identity=min_identity, max_rounds=CHUNK,
                                   max_len=max_len, tip_len=TIP,
                                   carrier={"R": 0, "L": 0} if indexed and adjacent else {"R": depth, "L": depth})
        else:
            other = len(seed_l) if one == "R" else len(seed_r)
            res = extend_insertion(seed_r, seed_l, pool, ref=None, min_identity=min_identity, max_rounds=CHUNK,
                                   max_len=max(max_len - other, 1), tip_len=TIP, one_sided=one,
                                   carrier={"R": depth, "L": depth})
        rounds += max(res.rounds, 1)
        for rid, d in res.recruited.items():
            if rid not in recruited or (d["chosen"] and not recruited[rid]["chosen"]):
                recruited[rid] = d
        if res.bridged is not None:
            br = res.bridged
            return dict(seq=br.seq, seed_r=br.seq, seed_l="", topology="circular", stop_r="circle", stop_l="circle",
                        rounds=rounds, meet=(br.r_start, br.r_start + br.overlap), recruited=recruited, joins={})
        if one != "L":
            seed_r = res.seed_r
        if one != "R":
            seed_l = res.seed_l
        grew = len(seed_r) + len(seed_l) > before
        new_hard = False
        for side in ("R", "L"):
            if hard[side] or (one and side != one):
                continue
            w = seed_r if side == "R" else seed_l
            a = ref.arrival(w, side, min_identity, grown=len(w) - was[side]) if ref is not None else None
            if a is not None:
                novel, where = a
                if side == "R":
                    seed_r = seed_r[:novel]
                else:
                    seed_l = seed_l[len(seed_l) - novel:]
                hard[side] = f"enters_reference@{where}"; new_hard = True
                continue
            j = finished.entered(w, side, min_identity) if finished is not None else None
            if j is not None:
                hard[side] = f"joins:{j[0]}"; joins[side] = j; new_hard = True
        if res.status in ("self_copy", "max_len"):
            soft = {s: res.status for s in ("R", "L")}
            break
        if not grew and not new_hard:
            soft.update(_parse_status(res.status, one))
            break
    else:
        if rounds >= max_rounds:
            soft = {s: "max_rounds" for s in ("R", "L")}
    return dict(seq=seed_l + seed_r, seed_r=seed_r, seed_l=seed_l, topology="linear", stop_r=hard["R"] or soft["R"] or "no_growth",
                stop_l=hard["L"] or soft["L"] or "no_growth", rounds=rounds, meet=meet, recruited=recruited,
                joins=joins)


def closes(seq: str, pool, min_identity: float):
    """A linear sequence whose end overlaps its start is a circle: (one turn, meeting window) or None."""
    half = len(seq) // 2
    if half < 1000:
        return None
    br = bridge_tails({"R": seq[half:]}, {"L": seq[:half]}, min_overlap=1000, min_identity=min_identity)
    if br is None:
        return None
    return br.seq, (br.r_start, br.r_start + br.overlap)


def _overlap_shared(pool, br, circular: bool) -> bool:
    """M145 in read form on a join of two SEPARATE walks (`pool.overlap_is_shared`): the overlap is one molecule's
    only when the reads do not carry it between >= 2 other sequences on one side (an IS, a conserved gene). The
    flanks the test needs are the joined sequence's own ends. Used where two walks from different seeds are joined
    (`join`): a walk the brake stopped ends inside a shared block, and the next walk through that block would be
    glued to it. NOT used on the closure of the two walks of one seed: in a phage population of mosaic strains the
    reads of the other strains carry the overlap and leave the walk's strain a few kb on, each into its own variant,
    which the test reads as other places (hotspring_1: the 139 kb circle that matches a 137 kb contig was refused).
    A closure is judged after the fact, by the junctions of the closed element (`unproven_circle`)."""
    n = len(br.seq)
    if circular:
        return overlap_is_shared(pool, br.seq, br.r_start, br.r_start + br.overlap, br.seq[-1000:], br.seq[:1000])
    if n < 2600:
        return False
    o_st = min(max(br.r_start - 1000, 0), n - 2000)
    return overlap_is_shared(pool, br.seq[1000:n - 1000], o_st, min(o_st + br.overlap, n - 2000), br.seq[:1000], br.seq[n - 1000:])


def join(w: dict, finished: Finished, pool, min_identity: float):
    """A walk that ran into finished elements. End to start (the walk's tip is the element's end, read on) the two
    are one molecule and are joined; anywhere else the walk is linked to the element at that point and both stay.
    Returns ([ids of the elements joined into the walk], [link notes]); `w` becomes the joined walk. A walk that ran
    into the SAME element on both sides is joined once; whether the result is a circle is `closes`' question."""
    links, merged = [], []
    for side in ("R", "L"):
        if side not in w["joins"]:
            continue
        eid, strand = w["joins"][side]
        if eid in merged:
            continue
        e = finished.elements.get(eid)
        if e is None or e.topology == "circular":
            links.append(f"{side}:{eid}")
            continue
        b = e.seq if strand == "+" else revcomp(e.seq)
        br = (bridge_tails({"w": w["seq"]}, {"e": b}, min_overlap=1000, min_identity=min_identity) if side == "R"
              else bridge_tails({"e": b}, {"w": w["seq"]}, min_overlap=1000, min_identity=min_identity))
        if br is None or _overlap_shared(pool, br, False):
            links.append(f"{side}:{eid}")
            continue
        far = (e.stop_r if strand == "+" else e.stop_l) if side == "R" else (e.stop_l if strand == "+" else e.stop_r)
        w["seq"] = br.seq
        w["stop_r" if side == "R" else "stop_l"] = far
        w["rounds"] += e.rounds
        merged.append(eid)
    return merged, links


# ---------------------------------------------------------------------------------------------------------------
# the reads of an element: depth, absorbed seed reads, junctions
# ---------------------------------------------------------------------------------------------------------------
def census(el: Element, pool, min_identity: float, min_support: int, reach: int) -> dict:
    """Every pool read on the element, once. Returns read -> (q_st, q_en) of its aligned part (read coordinates);
    fills the element's depth and junctions. A circle is read on as many turns as hold one turn plus the longest
    read (`reach`), so that a read across the origin, or a read that goes round a small circle several times, is one
    alignment; of equal alignments the one that begins in the first turn is taken."""
    L = len(el.seq)
    circ = el.topology == "circular"
    probe = (el.seq * ((L + reach) // L + 1))[:L + reach] if circ else el.seq
    reads = recruit_matching(pool, probe, min_identity=min_identity) if hasattr(pool, "recruit") else dict(pool)
    al = mappy.Aligner(seq=probe, preset=platform.active().map_preset)
    diff = np.zeros(L + 1, dtype=np.int64)
    aligned, leaves, spans = {}, [], []
    for rid, s in reads.items():
        best = None
        for h in al.map(s):
            if h.mlen >= ALN_MIN and h.mlen / max(h.blen, 1) >= min_identity and \
                    (best is None or (h.mlen, -h.r_st) > (best.mlen, -best.r_st)):
                best = h
        if best is None:
            continue
        h = best
        aligned[rid] = (h.q_st, h.q_en)
        a, b = h.r_st, h.r_en
        spans.append((a, b))
        x = a
        while x < b:                                     # turn by turn on a circle; one piece on a linear element
            nxt = min(b, (x // L + 1) * L)
            diff[x % L] += 1; diff[(nxt - 1) % L + 1] -= 1
            x = nxt
        q = s if h.strand == 1 else revcomp(s)
        q_st, q_en = (h.q_st, h.q_en) if h.strand == 1 else (len(s) - h.q_en, len(s) - h.q_st)
        # the ends of the probe are the ends of what is known (linear) or an artefact of the doubled origin (circle)
        if len(s) - q_en >= LEAVE and b < len(probe) - SLACK:
            leaves.append(("R", (b - 1) % L + 1, rid, q[q_en:]))
        # (a circle read across the origin is ONE alignment on the doubled probe and the longest, so a best hit that
        # begins at the origin with the read's own bases before it is a read that comes in there, not an artefact)
        if q_st >= LEAVE and (circ or a > SLACK):
            leaves.append(("L", a % L + 1, rid, q[:q_st]))
    depth = np.cumsum(diff[:L])
    el.n_reads = len(aligned)
    el.min_depth, el.median_depth = (int(depth.min()), int(np.median(depth))) if L else (0, 0)
    el.junctions = _junctions(el, leaves, al, L, min_support, circ)
    el._depth = depth
    el._spans, el._probe_len = spans, len(probe)
    return aligned


def _unspanned(el: Element, jl: Junction, jr: Junction) -> bool:
    """Reads come in at jl and leave at jr, the stretch between is longer than an att core, and no read holds it
    with the element's sequence on both sides."""
    L = len(el.seq)
    x = (jr.pos - jl.pos + 1) % L
    if x <= CORE_MAX or x > L - 1000:
        return False
    lo, hi = jl.pos - 1 - LEAVE, jl.pos - 1 + x + LEAVE
    return not any((a <= lo + k and b >= hi + k) for a, b in el._spans for k in range(0, el._probe_len, L))


def unproven_circle(el: Element):
    """Does the circle pass through a repeat no read spans? -> (pL, pR) or None.

    Two copies of a repeat X longer than the reads on ONE linear molecule (a .. X .. S .. X .. b) make the two walks
    of S meet inside X (or one of them leave X by the other copy's side), and the joined sequence is a circle of
    S + X that no molecule is. The reads say so: at X's start they come in from another sequence (an entering
    junction at pL), at its end they leave into another one (a leaving junction at pR), and no read holds X with the
    circle's sequence on both sides. An att core is the same picture with a short X that every read spans (`forms`),
    hence the test on the span, not on a length. Only EXTERNAL junctions count: another strain's variant of a
    stretch comes back to the element (`forms` has made those `variant`). The answer is a caveat on the element's
    row, not a refusal (hotspring_1: the 139 kb circle that five reads close and a 137 kb contig matches has such a
    stretch of 19.7 kb between two junctions whose contexts end before they come back)."""
    for jl in (j for j in el.junctions if j.kind == "external" and j.side == "L"):
        for jr in (j for j in el.junctions if j.kind == "external" and j.side == "R"):
            if _unspanned(el, jl, jr):
                return jl.pos, jr.pos
    return None


def _junctions(el: Element, leaves: list, al, L: int, min_support: int, circ: bool = False) -> list:
    out = []
    for side in ("R", "L"):
        group = sorted((x for x in leaves if x[0] == side), key=lambda x: x[1])
        if circ and len(group) > 1 and group[0][1] + L - group[-1][1] <= SLACK:
            # positions L-10 and 5 are one place on a circle: start the list behind its largest gap
            gaps = [group[k][1] - group[k - 1][1] for k in range(1, len(group))]
            k = gaps.index(max(gaps)) + 1
            group = group[k:] + [(x[0], x[1] + L) + x[2:] for x in group[:k]]
        i = 0
        while i < len(group):
            j = i + 1
            while j < len(group) and group[j][1] - group[j - 1][1] <= SLACK:
                j += 1
            clusters = []                                 # [[members]], one per context
            for x in sorted(group[i:j], key=lambda x: -len(x[3])):
                out_ward = x[3] if side == "R" else revcomp(x[3])       # read away from the element
                for c in clusters:
                    if _same_context(out_ward[:600], c[0][4][:600]):
                        c.append(x + (out_ward,)); break
                else:
                    clusters.append([x + (out_ward,)])
            for c in clusters:
                if len({m[2] for m in c}) < min_support:
                    continue
                pos = (statistics.multimode([m[1] for m in c])[0] - 1) % L + 1
                ctx = c[0][3]                             # the longest context, element orientation
                jn = Junction(el.id, pos, side, sorted({m[2] for m in c}), "external", context=ctx)
                land = None
                for h in al.map(ctx):
                    if h.mlen >= LEAVE and h.mlen / max(h.blen, 1) >= 0.9 and (land is None or h.mlen > land.mlen):
                        land = h
                near = land is not None and (land.q_st <= 100 if side == "R" else land.q_en >= len(ctx) - 100)
                if near:
                    jn.kind = "internal"
                    p = (land.r_st % L + 1 if side == "R" else (land.r_en - 1) % L + 1) if land.strand == 1 else \
                        ((land.r_en - 1) % L + 1 if side == "R" else land.r_st % L + 1)
                    jn.lands = f"{p}" + ("" if land.strand == 1 else "(-)")
                out.append(jn)
            i = j
    return sorted(out, key=lambda x: (x.pos, x.side))


def extend_context(el: Element, jn: Junction, pool, min_identity: float, ref: Optional[Reference]) -> str:
    """The other context of an external junction, walked on for FLANK bases (one-sided, anchored in 3 kb of the
    element so that only reads of this junction extend it); placed in the reference when there is one."""
    n = len(jn.reads)
    if jn.side == "R":
        A = min(3000, len(el.seq))
        anchor = (el.seq + el.seq)[len(el.seq) + jn.pos - A:len(el.seq) + jn.pos] if el.topology == "circular" \
            else el.seq[max(0, jn.pos - 3000):jn.pos]
        res = extend_insertion(anchor + jn.context, "", pool, ref=None, one_sided="R", min_identity=min_identity,
                               carrier={"R": n, "L": n}, max_rounds=CHUNK, max_len=len(anchor) + FLANK, tip_len=TIP)
        ctx = res.seed_r[len(anchor):][:FLANK]
    else:
        anchor = (el.seq + el.seq)[jn.pos - 1:jn.pos - 1 + min(3000, len(el.seq))] if el.topology == "circular" \
            else el.seq[jn.pos - 1:jn.pos - 1 + 3000]
        res = extend_insertion("", jn.context + anchor, pool, ref=None, one_sided="L", min_identity=min_identity,
                               carrier={"R": n, "L": n}, max_rounds=CHUNK, max_len=len(anchor) + FLANK, tip_len=TIP)
        ctx = res.seed_l[:len(res.seed_l) - len(anchor)][-FLANK:]
    if len(ctx) < len(jn.context):
        ctx = jn.context
    if ref is not None and len(ctx) >= ALN_MIN:
        p = ref.placed(ctx, min_identity, cover=0.8)
        if p is not None:
            ctg, st, en, strand = p
            # the base of the host next to the element
            pos = (st if strand == "+" else en) if jn.side == "R" else (en if strand == "+" else st)
            jn.host = f"{ctg}:{pos}" + ("" if strand == "+" else "(-)")
    return ctx


def _place_context(jn: Junction, ctx: str, ref: Optional[Reference], min_identity: float) -> None:
    if ref is not None and len(ctx) >= ALN_MIN and not jn.host:
        p = ref.placed(ctx, min_identity, cover=0.8)
        if p is not None:
            ctg, st, en, strand = p
            pos = (st if strand == "+" else en) if jn.side == "R" else (en if strand == "+" else st)
            jn.host = f"{ctg}:{pos}" + ("" if strand == "+" else "(-)")


def _returns(el: Element, ctx: str) -> bool:
    """Does the other context come back to the element? Then it is a VARIANT of the element (another strain's
    version of a stretch: an inserted, deleted or replaced piece, after which the backbone goes on), not another
    place. Asked of the context walked on by FLANK bases (`extend_context`): a replaced gene cassette is longer
    than what the junction's own reads show beyond the junction."""
    if len(ctx) < 2 * LEAVE:
        return False
    al = mappy.Aligner(seq=el.seq + el.seq[:FLANK] if el.topology == "circular" else el.seq,
                       preset=platform.active().map_preset)
    return any(h.mlen >= 1000 and h.mlen / max(h.blen, 1) >= 0.9 for h in al.map(ctx))


def forms(el: Element, pool, min_identity: float, ref: Optional[Reference]) -> None:
    """The element's other forms, from its junctions.

    A circle with an entering junction at pL and a leaving junction at pR, pR - pL + 1 = |core| in [0, CORE_MAX]:
    the reads of the integrated copy come in from the host at the core's first base and leave into the host after its
    last one (host O body O host), so the integrated form is hostL + the circle opened at pL + the core again + hostR.
    A linear walk through an element some cells lack: the reads of the empty site leave at a and land at b > a
    (internal junction), and the element is the walk between them.
    A junction's context is walked on (`extend_context`) only where a decision needs it: the two junctions of an
    integrated copy, and the two of a repeat no read spans (`unproven_circle`); a context that comes back to the
    element makes its junction a `variant` (`_returns`), which is neither."""
    L = len(el.seq)
    ext = [j for j in el.junctions if j.kind == "external"]
    if el.topology == "circular":
        lefts, rights = [j for j in ext if j.side == "L"], [j for j in ext if j.side == "R"]
        pairs = [(jl, jr) for jl in lefts for jr in rights if (jr.pos - jl.pos + 1) % L <= CORE_MAX]
        pairs += [(jl, jr) for jl in lefts for jr in rights if _unspanned(el, jl, jr)]
        ctxs = {}
        for j in {id(x): x for pr in pairs for x in pr}.values():
            ctxs[id(j)] = extend_context(el, j, pool, min_identity, ref)
            if _returns(el, ctxs[id(j)]):
                j.kind, j.host = "variant", ""
        for jl, jr in pairs:
            core = (jr.pos - jl.pos + 1) % L
            if core > CORE_MAX or jl.kind != "external" or jr.kind != "external":
                continue
            opened = el.seq[jl.pos - 1:] + el.seq[:jl.pos - 1]
            seq = ctxs[id(jl)] + opened + opened[:core] + ctxs[id(jr)]
            host = "/".join(x for x in (jl.host, jr.host) if x)
            el.forms.append((f"{el.id}_integrated_{jl.pos}", "integrated", seq,
                             f"core {core} bp at {jl.pos}; {len(jl.reads)} + {len(jr.reads)} reads; "
                             f"host flanks {len(ctxs[id(jl)])} + {len(ctxs[id(jr)])} bp" + (f"; host {host}" if host else "")))
            el.host_site = el.host_site or host
            el.boundary = "circle+junctions"
        for j in ext:
            if j.kind == "external":
                _place_context(j, j.context, ref, min_identity)
    else:
        for j in el.junctions:
            if j.kind != "internal" or j.side != "R" or j.lands.endswith("(-)"):
                continue
            b = int(j.lands)
            if b > j.pos + 1:
                el.forms.append((f"{el.id}_{j.pos + 1}_{b - 1}", "excisable_interval", el.seq[j.pos:b - 1],
                                 f"{len(j.reads)} reads join {j.pos} to {b} (the site without the interval)"))
                el.boundary = el.boundary or "junctions"
            elif b < j.pos:
                el.forms.append((f"{el.id}_{b}_{j.pos}", "circle_or_tandem_interval", el.seq[b - 1:j.pos],
                                 f"{len(j.reads)} reads join {j.pos} back to {b}"))
                el.boundary = el.boundary or "junctions"
        for j in ext:
            _place_context(j, j.context, ref, min_identity)
        hosts = [j.host for j in ext if j.host]
        if hosts and not el.host_site:
            el.host_site = "/".join(hosts)


def circle_proof(el: Element, pool, workdir: str, min_support: int) -> None:
    """`circle.CircleTester` on the closed element: reads across END -> START, aligned end to end along the circle and
    explained by no linear molecule (M58). The tester wants a host contig; the element's own linear sequence carries
    no END -> START, so it gates nothing."""
    if el.topology != "circular" or not hasattr(pool, "recruit"):
        return
    from .circle import CircleTester
    fa = os.path.join(workdir, f"{el.id}.linear.fa")
    with open(fa, "w") as fh:
        fh.write(f">{el.id}\n{el.seq}\n")
    pysam.faidx(fa)
    with pysam.FastaFile(fa) as ff:
        r = CircleTester(pool, ff, min_support=min_support, scan_assembly=False).test(el.seq, el.id, kind="DEL")
    if r is not None:
        el.circ_status, el.circ_reads = r.status, r.reads


# ---------------------------------------------------------------------------------------------------------------
# one component: depth, walk, finishing (a job a forked worker can do)
# ---------------------------------------------------------------------------------------------------------------
def self_period(S: str, min_identity: float) -> int:
    """The unit length of a read that is tandem copies of one unit END TO END, else 0.

    hotspring_1 (an amplified library): the 9,448 bp read of a 4,745 bp circle holds almost two turns, and its ends
    miss each other by 12 bases, so no suffix of it meets a prefix; the walk went round until the reads were used
    up and the element came out linear. A circle shorter than the reads shows in ONE read: the read aligned to
    itself one unit on holds the read from its start to its end (a tandem repeat inside a genome does not: the
    flanks are not periodic)."""
    if len(S) < 2000:
        return 0
    best = 0
    # every chain is kept (-P): the copy one unit on is a secondary of the read's alignment to itself
    for h in mappy.Aligner(seq=S, preset=platform.active().map_preset, extra_flags=0x800000, best_n=50).map(S):
        off = abs(h.r_st - h.q_st)
        if h.strand != 1 or off < 500 or h.mlen / max(h.blen, 1) < min_identity:
            continue
        if h.q_en - h.q_st >= 0.9 * (len(S) - off) and (best == 0 or off < best):
            best = off
    return best


def finish_element(el: Element, pool, workdir: str, ref: Optional[Reference], records: dict, min_identity: float,
                   min_support: int, reach: int) -> dict:
    """Polish, the reads of the element (depth, junctions), its other forms, the circle proof, the records where it
    arrives. Changes only `el`; returns read -> (q_st, q_en) of the reads on it (what the caller absorbs)."""
    circ = el.topology == "circular"
    tt = [time.time()]
    pol, _note, crossing = polish_assembled(el.seq, pool, el.seq[-2000:] if circ else "", el.seq[:2000] if circ else "",
                                            min_identity=min_identity, meet=getattr(el, "_meet", None))
    if pol:
        el.seq = pol
    el.closure_reads = crossing
    tt.append(time.time())
    aligned = census(el, pool, min_identity, min_support, reach)
    if not circ and len(el.seq) and el.min_depth < min_support:
        # an end only one read carries is that read, not the element: cut to where min_support reads agree
        ok = np.nonzero(el._depth >= min_support)[0]
        if len(ok) and (ok[0] > 0 or ok[-1] < len(el.seq) - 1):
            cut_l, cut_r = int(ok[0]), int(len(el.seq) - 1 - ok[-1])
            el.seq = el.seq[ok[0]:ok[-1] + 1]
            el.note += f"ends cut to >= {min_support} reads ({cut_l} + {cut_r} bp);"
            aligned = census(el, pool, min_identity, min_support, reach)
    tt.append(time.time())
    forms(el, pool, min_identity, ref)
    rings = [f for f in el.forms if f[1] == "circle_or_tandem_interval"] if not circ else []
    if rings and not getattr(el, "_ringed", False):
        # the walk left the element at its att site into the host (a fork is decided by the best read) and the
        # element's own circle reads join its end back to its start: the element is that interval, the walk
        # around it is its integrated form, which the circle's own junctions give again
        ring = max(rings, key=lambda f: len(f[2]))
        el._ringed = True
        el.note += f"a circle inside a linear walk of {len(el.seq)} bp ({ring[3]});"
        el.seq, el.topology, el.stop_r, el.stop_l = ring[2], "circular", "circle", "circle"
        el._meet, el.forms, el.junctions, el.boundary, el.host_site = None, [], [], "", ""
        return finish_element(el, pool, workdir, ref, records, min_identity, min_support, reach)
    bad = unproven_circle(el) if el.topology == "circular" else None
    if bad is not None:
        # unproven is never a gate (AUDIT_ROUND): the circle stands as the reads closed it, and the row says what no
        # read shows. A circle that shares the stretch with another molecule, a mosaic population whose strains
        # leave the walk's strain at both ends of it and do not come back within the context walked, and one linear
        # molecule with two copies of the stretch all give these reads.
        pl, pr = bad
        x = (pr - pl + 1) % len(el.seq)
        el.caveat = f"unspanned_stretch:{x}bp@{pl}-{pr}"
        el.note += (f"reads enter at {pl} from another sequence and leave at {pr} into another, and no read holds the {x} bp "
                    f"between with the circle on both sides;")
    tt.append(time.time())
    circle_proof(el, pool, workdir, min_support)
    tt.append(time.time())
    el._timing = {name: tt[k + 1] - tt[k] for k, name in enumerate(("polish", "census", "forms", "circle"))}
    for where in [x.split("@", 1)[1] for x in (el.stop_l, el.stop_r) if x.startswith("enters_reference@")] + \
            [j.host for j in el.junctions if j.host]:
        m = re.match(r"(.+):(\d+)", where)
        if m:
            for rid in records_near(records, m.group(1), int(m.group(2))):
                if rid not in el.records:
                    el.records.append(rid)
    ids = [d["identity"] for d in el.recruited.values() if d.get("chosen")]
    if ids:
        el.id_median, el.id_min = round(statistics.median(ids), 5), round(min(ids), 5)
    if not el.boundary:
        el.boundary = "circle" if el.topology == "circular" else \
            ("ends" if all(x.startswith("enters_reference") for x in (el.stop_r, el.stop_l)) else "unresolved")
    if el.median_depth < min_support:
        # hotspring_2 el0009: a 666 bp "circle" no read of the pool holds at the read standard (a tandem repeat read
        # as a unit). Said on the row, like every other thing the reads leave open.
        el.caveat = (el.caveat + ";" if el.caveat else "") + f"thin:median_depth_{el.median_depth}"
    el._depth = None                                       # per-base array: not needed beyond this point
    return aligned


_CTX: dict = {}        # what a walk job needs: set by run() before the workers are forked (they inherit it)


def _worker_init() -> None:
    """A forked worker shares the parent's indexes (memory, read only) but must not share its file handles."""
    pool, ref = _CTX["pool"], _CTX["ref"]
    if hasattr(pool, "recruit"):
        pool.fa = pysam.FastaFile(pool.fasta)
    if ref is not None:
        ref.fa = pysam.FastaFile(ref.fasta)
        ref.ref._fa = None


def _walk_job(job: tuple) -> dict:
    """One component: the depth at its seed, the walk, and (when the walk ran into no finished element) the element
    finished. `job` = (element id, [(starting read, its sequence, the cut)], [(id, seq, topology, stop_r, stop_l)] of
    the elements finished so far). The starting reads are asked in turn for the depth across their cut; the first
    with >= min support starts the walk (one read at an end of its molecule, or of another strain, does not make
    the component low: hotspring_1, a 7 kb circle on five reads whose most central read had one read across)."""
    c = _CTX
    eid, cands, done = job
    pool, ref, mi = c["pool"], c["ref"], c["min_identity"]
    depth, best = 0, 0
    for start, S, mid in cands:
        depth = seed_depth(S, mid, pool, mi)
        best = max(best, depth)
        if depth >= c["min_support"]:
            break
    else:
        return dict(kind="low", depth=best, start=cands[0][0])
    t0 = time.time()
    period = self_period(S, mi)
    if period:
        k = (len(S) - period) // 2
        el = Element(eid, S[k:k + period], "circular", "circle", "circle", 0, start, depth)
        el._meet = None
        el.boundary = "circle_concatemer"
        el.note = (f"the starting read ({len(S)} bp) is {len(S) / period:.1f} turns of this unit end to end: a circle read "
                   f"round more than once (a rolling-circle product, a concatemer); a tandem array longer than the read "
                   f"reads the same;")
        w = dict(seq=el.seq, topology="circular", stop_r="circle", stop_l="circle", rounds=0, meet=None, recruited={}, joins={})
    else:
        fin = c.setdefault("fin", Finished(c["workdir"]))
        keys = {(d[0], len(d[1])) for d in done}
        for k_ in [k_ for k_, e in fin.elements.items() if (k_, len(e.seq)) not in keys]:
            fin.remove(k_)
        for d in done:
            if d[0] not in fin.elements:
                fin.add(Element(d[0], d[1], d[2], d[3], d[4]))
        w = walk(S[mid:], S[:mid], pool, depth, min_identity=mi, max_len=c["max_len"], ref=ref, finished=fin)
        el = None
        if not w["joins"]:
            el = Element(eid, w["seq"], w["topology"], w["stop_r"], w["stop_l"], w["rounds"], start, depth,
                         recruited=w["recruited"])
            el._meet = w["meet"]
    tw = time.time() - t0
    aligned = None
    if el is not None:
        aligned = finish_element(el, pool, c["workdir"], ref, c["records"], mi, c["min_support"], c["reach"])
    return dict(kind="walk", w=w, el=el, aligned=aligned, depth=depth, seconds=tw, start=start)


# ---------------------------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Result:
    seeds: list
    sites: list
    elements: list
    seed_status: dict              # seed id -> (status, where)
    read_status: dict              # seed read -> (status, where)
    read_hits: dict                # seed read -> [Hit]
    fragments: dict                # low-depth starting reads: read -> sequence
    stats: dict


def _components(read_hits: dict) -> list:
    """Reads that carry the same seed are one component (union-find over the read x seed table; no alignment)."""
    parent = {r: r for r in read_hits}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    first = {}
    for r, hits in read_hits.items():
        for h in hits:
            if h.seed in first:
                parent[find(r)] = find(first[h.seed])
            else:
                first[h.seed] = r
    comps: dict = {}
    for r in read_hits:
        comps.setdefault(find(r), []).append(r)
    return list(comps.values())


def run(seeds: list, pool, workdir: str, *, ref_fasta: Optional[str] = None, vcfs=None, keep: Optional[Callable] = None,
        min_identity: float = 0.99, max_len: int = 200000, min_support: int = 2, close_contigs: bool = False,
        threads: int = 1, log=None) -> Result:
    """Steps 0 to 11 of the module docstring / DESIGN "Seed-extension assembly"."""
    os.makedirs(workdir, exist_ok=True)
    t0 = time.time()
    stats: dict = {"seeds": len(seeds)}
    by_id = {s.id: s for s in seeds}
    seed_status = {s.id: ("too_short", "") for s in seeds if len(s.seq) < MIN_SHORT}
    for s in seeds:
        period = low_complexity(s.seq) if s.id not in seed_status else 0
        if period:
            seed_status[s.id] = ("low_complexity", f"period {period}")     # names no place: not searched, not walked
    short = [s for s in seeds if MIN_SHORT <= len(s.seq) < SHORT_SEED and s.id not in seed_status]
    long_ = [s for s in seeds if len(s.seq) >= SHORT_SEED and s.id not in seed_status]
    stats["seeds_low_complexity"] = sum(1 for v in seed_status.values() if v[0] == "low_complexity")
    ref = Reference(ref_fasta, max_len) if ref_fasta else None
    records = read_vcf_records(vcfs)
    sites: dict = {}

    def site_at(ctg: str, start: int, end: int) -> Site:
        return place_site(sites, ref, records, ctg, start, end)

    # step 0: seeds the reference holds are not walked
    if ref is not None:
        hits = scan_short(short, one_line_fasta(ref_fasta, workdir), workdir, keep, tag="ref", threads=threads) if short else {}
        for ctg, hs in hits.items():
            for h in hs:
                st = site_at(ctg, h.start + 1, h.end)
                st.seeds.add(h.seed)
                st.hits.append((h.seed, h.start + 1, h.end, h.strand))
                seed_status[h.seed] = ("in_reference", ctg)
        for s in long_:
            p = ref.placed(s.seq, min_identity)
            if p is not None:
                site_at(p[0], p[1], p[2]).seeds.add(s.id)
                seed_status[s.id] = ("in_reference", p[0])
    # ... and the seeds an InDel record holds in its inserted sequence (an element the reference lacks and Finddel
    # found: the record is the element, with both of its forms)
    inserts = read_vcf_inserts(vcfs)
    if inserts and short:
        for key, hs in scan_short(short, {k: v[2] for k, v in inserts.items()}, workdir, keep, tag="records").items():
            ctg, pos, seq, rid = inserts[key]
            st = Site(ctg, pos, pos, ref.lengths.get(ctg, 0) if ref is not None else 0, boundary="record",
                      element_start=pos, element_end=pos, records=[rid], insert=seq)
            sites.setdefault(ctg, []).append(st)
            for h in hs:
                st.seeds.add(h.seed)
                st.hits.append((h.seed, h.start + 1, h.end, h.strand))
                seed_status.setdefault(h.seed, ("in_record", rid))
    stats["seeds_in_reference"] = sum(1 for v in seed_status.values() if v[0] in ("in_reference", "in_record"))
    stats["seconds_reference_seeds"] = round(time.time() - t0, 1); t1 = time.time()
    _say(log, f"[seed-extend] {len(seeds)} seeds: {stats['seeds_low_complexity']} low-complexity, "
              f"{stats['seeds_in_reference']} held by the reference ({stats['seconds_reference_seeds']}s)")

    # step 1: the reads that carry the remaining seeds, one pass
    todo_short = [s for s in short if s.id not in seed_status]
    todo_long = [s for s in long_ if s.id not in seed_status]
    source = pool.fasta if hasattr(pool, "recruit") else dict(pool)
    read_hits = scan_short(todo_short, source, workdir, keep, tag="pool", threads=threads) if todo_short else {}
    for s in todo_long:
        for rid, hs in long_seed_reads(s, pool, min_identity).items():
            read_hits.setdefault(rid, []).extend(hs)
    found = {h.seed for hs in read_hits.values() for h in hs}
    for s in todo_short + todo_long:
        if s.id not in found:
            seed_status[s.id] = ("no_reads", "")
    stats["seed_reads"] = len(read_hits)
    stats["seconds_read_scan"] = round(time.time() - t1, 1); t1 = time.time()
    _say(log, f"[seed-extend] {len(todo_short) + len(todo_long)} seeds searched in the reads: {len(found)} found on "
              f"{len(read_hits)} reads ({stats['seconds_read_scan']}s)")
    get = pool.get if hasattr(pool, "recruit") else (lambda ids: {i: pool[i] for i in ids})
    read_seq = get(list(read_hits))

    # step 3: seed reads the reference holds (the guard behind step 0)
    read_status: dict = {}
    if ref is not None:
        for rid, s in read_seq.items():
            p = ref.placed(s, min_identity)
            if p is not None:
                st = site_at(p[0], p[1], p[2])
                st.reads.add(rid)
                st.seeds.update(h.seed for h in read_hits[rid])
                read_status[rid] = ("in_reference", p[0])
    for n, st in enumerate((s for ss in sites.values() for s in ss), 1):
        st.id = f"site{n:04d}"
    stats["reads_in_reference"] = len(read_status)
    stats["seconds_reference_reads"] = round(time.time() - t1, 1); t1 = time.time()
    _say(log, f"[seed-extend] {len(read_status)} of {len(read_hits)} seed reads lie in the reference "
              f"({stats['seconds_reference_reads']}s)")

    # steps 2, 4: components, strongest first (most distinct seeds of one group, then reads)
    open_reads = {r: hs for r, hs in read_hits.items() if r not in read_status}
    comps = _components(open_reads)

    def strength(comp):
        per_group: dict = {}
        for r in comp:
            for h in open_reads[r]:
                per_group.setdefault(by_id[h.seed].group, set()).add(h.seed)
        return (max(len(v) for v in per_group.values()), len(comp))
    comps.sort(key=strength, reverse=True)
    stats["components"] = len(comps)
    _say(log, f"[seed-extend] {len(open_reads)} seed reads in {len(comps)} components to walk")

    finished = Finished(workdir)
    elements, fragments = [], {}
    n_el = [1]                                             # element ids are never reused (a joined element is removed)
    timing: dict = {}
    reach = pool.length_quantile(1.0) if hasattr(pool, "length_quantile") else max((len(v) for v in pool.values()), default=0)
    n_walks = 0

    def absorb(el: Element, aligned: dict) -> None:
        """The seed reads whose seed lies in their aligned part on the element are the element's."""
        for rid, (q_st, q_en) in aligned.items():
            if rid in open_reads and read_status.get(rid, ("",))[0] in ("", "low_depth"):
                inside = [h for h in open_reads[rid] if h.start >= q_st - SLACK and h.end <= q_en + SLACK]
                if inside:
                    read_status[rid] = ("absorbed", el.id)
                    el.seed_reads.add(rid)
                    el.seeds.update(h.seed for h in inside)
        for k, v in (getattr(el, "_timing", None) or {}).items():
            timing[k] = timing.get(k, 0.0) + v

    def finish(el: Element) -> None:
        absorb(el, finish_element(el, pool, workdir, ref, records, min_identity, min_support, reach))

    # --close-contigs: a linear contig within the budget that holds seeds is a fragment of an element (hifiasm
    # splits a phage population into pieces); its two ends are the seeds of a walk that closes or extends it
    if close_contigs and ref is not None:
        for st in [x for ss in sites.values() for x in ss if x.boundary == "contig_fragment"]:
            contig = ref.fa.fetch(st.contig).upper()
            K = min(20000, len(contig) // 2)
            if K < 1500:
                continue
            ends = [_junction_reads(pool, contig[K - 1000 - 2000:K - 1000] if K >= 3000 else contig[:K // 2],
                                    contig[K - 1000:K + 1000] if K >= 3000 else contig[K // 2:K], min_identity=min_identity) or 0,
                    _junction_reads(pool, contig[-K - 1000:-K + 1000] if K >= 3000 else contig[-K:-K // 2],
                                    contig[-K + 1000:-K + 3000] if K >= 3000 else contig[-K // 2:], min_identity=min_identity) or 0]
            depth = min(ends)
            if depth < min_support:
                continue
            n_walks += 1
            w = walk(contig[-K:], contig[:K], pool, depth, adjacent=False, min_identity=min_identity,
                     max_len=max_len, ref=None, finished=finished)
            if w["topology"] == "circular":
                seq = contig[K:len(contig) - K] + w["seq"]
            else:
                seq = w["seed_l"] + contig[K:len(contig) - K] + w["seed_r"]
            if len(seq) <= len(contig) and w["topology"] != "circular":
                continue                                   # nothing beyond the contig: it stays a fragment
            el = Element(f"el{n_el[0]:04d}", seq, w["topology"], w["stop_r"], w["stop_l"], w["rounds"],
                         st.contig, depth, recruited=w["recruited"])
            n_el[0] += 1
            el._meet = None
            el.seeds.update(st.seeds)
            el.note = f"contig {st.contig} ({len(contig)} bp) " + ("closed" if el.topology == "circular" else "extended") + " from its ends;"
            elements.append(el)
            st.boundary = f"contig_{'closed' if el.topology == 'circular' else 'extended'}:{el.id}"
            finish(el)
            finished.add(el)
            _say(log, f"[seed-extend] {el.id}: {el.note} {len(el.seq)} bp {el.topology}")

    # steps 5 to 8: one walk per component that no finished element explains, `threads` components at a time. The
    # walks of one wave do not see each other; what they found is taken in the order of the components: a
    # component whose starting read an element taken earlier in the wave holds is that element's (its walk is
    # dropped), and a walk whose tip lies in such an element is joined or linked as if it had run into it.
    def central(r):
        n = len(read_seq[r])
        return max(min((h.start + h.end) // 2, n - (h.start + h.end) // 2) for h in open_reads[r])

    def next_job(comp):
        left = [r for r in comp if r not in read_status and len(read_seq[r]) >= MIN_READ]
        out = []
        for start in sorted(left, key=central, reverse=True)[:START_TRIES]:
            S = read_seq[start]
            h0 = max(open_reads[start], key=lambda h: min((h.start + h.end) // 2, len(S) - (h.start + h.end) // 2))
            out.append((start, S, min(max((h0.start + h0.end) // 2, 1000), len(S) - 1000)))
        return out or None

    _CTX.clear()
    _CTX.update(pool=pool, ref=ref, records=records, workdir=workdir, min_identity=min_identity, max_len=max_len,
                min_support=min_support, reach=reach)
    workers = None
    if threads > 1 and comps:
        import multiprocessing
        if ref is not None:
            ref.ref.idx, ref.ref.scan_idx                  # built here, once, before the workers are forked
        workers = multiprocessing.get_context("fork").Pool(threads, initializer=_worker_init)
    queue, n_dropped = list(comps), 0
    try:
        while queue:
            batch = []
            while queue and len(batch) < max(threads, 1):
                comp = queue.pop(0)
                j = next_job(comp)
                if j is not None:
                    batch.append((comp, j, f"el{n_el[0]:04d}"))
                    n_el[0] += 1
            if not batch:
                break
            done = [(e.id, e.seq, e.topology, e.stop_r, e.stop_l) for e in elements]
            jobs = [(eid, j, done) for _comp, j, eid in batch]
            results = workers.map(_walk_job, jobs, chunksize=1) if workers is not None else [_walk_job(x) for x in jobs]
            wave = set()
            for (comp, cands, eid), r in zip(batch, results):
                start = r["start"]
                S = next(x[1] for x in cands if x[0] == start)
                if start in read_status:                   # an element taken earlier in this wave holds the read
                    n_dropped += 1
                    continue
                if r["kind"] == "low":
                    for x in comp:
                        read_status.setdefault(x, ("low_depth", f"depth {r['depth']}"))
                    fragments[start] = S
                    continue
                n_walks += 1
                w, el, tw = r["w"], r["el"], r["seconds"]
                timing["walk"] = timing.get("walk", 0.0) + tw
                if el is not None and el.topology == "linear" and wave:
                    for side, stop in (("R", w["stop_r"]), ("L", w["stop_l"])):
                        j = finished.entered(w["seq"], side, min_identity)
                        if j is not None and j[0] in wave:
                            w["joins"][side] = j
                            w["stop_r" if side == "R" else "stop_l"] = f"joins:{j[0]}"
                merged, links = join(w, finished, pool, min_identity) if w["joins"] else ([], [])
                if merged:
                    el = finished.elements[merged[0]]
                    for other in merged[1:]:               # the walk joined two elements: they are one now
                        o = finished.elements[other]
                        el.seeds |= o.seeds; el.seed_reads |= o.seed_reads; el.recruited.update(o.recruited)
                        el.note += o.note + f"joined with {other};"
                        for x, v in list(read_status.items()):
                            if v[1] == other:
                                read_status[x] = (v[0], el.id)
                        elements.remove(o)
                        finished.remove(other)
                    el.seq, el.stop_r, el.stop_l, el.rounds = w["seq"], w["stop_r"], w["stop_l"], w["rounds"]
                    el.recruited.update(w["recruited"])
                    el.junctions, el.forms, el.boundary = [], [], ""
                    el.note += f"joined with the walk from {start};"
                    c = closes(el.seq, pool, min_identity)
                    if c is not None:
                        el.seq, el._meet = c
                        el.topology, el.stop_r, el.stop_l = "circular", "circle", "circle"
                    aligned = finish_element(el, pool, workdir, ref, records, min_identity, min_support, reach)
                elif w["joins"] or el is None:             # linked, not joined: the walk stands as its own element
                    el = Element(eid, w["seq"], w["topology"], w["stop_r"], w["stop_l"], w["rounds"], start, r["depth"],
                                 recruited=w["recruited"])
                    el._meet = w["meet"]
                    elements.append(el)
                    aligned = finish_element(el, pool, workdir, ref, records, min_identity, min_support, reach)
                else:
                    elements.append(el)
                    aligned = r["aligned"]
                if links:
                    el.note += "linked to " + ",".join(links) + ";"
                read_status[start] = ("walked", el.id)
                el.seed_reads.add(start)
                el.seeds.update(h.seed for h in open_reads[start])
                absorb(el, aligned)
                finished.add(el)
                wave.add(el.id)
                tm = getattr(el, "_timing", None) or {}
                _say(log, f"[seed-extend] {el.id}: {len(el.seq)} bp {el.topology}, stops {el.stop_l} / {el.stop_r}, "
                          f"{el.rounds} rounds, depth {el.median_depth}, {len(el.seeds)} seeds, {len(el.seed_reads)} seed reads "
                          f"(walk {tw:.0f}s " + " ".join(f"{k} {v:.0f}" for k, v in tm.items()) + f"; {len(queue)} components left, "
                          f"{time.time() - t1:.0f}s)")
    finally:
        if workers is not None:
            workers.close()
            workers.join()
    stats["walks_dropped"] = n_dropped

    for r in open_reads:
        read_status.setdefault(r, ("not_walked", "read shorter than the walk needs"))
    # a seed's status is the best of its reads'
    rank = {"walked": 0, "absorbed": 0, "in_reference": 1, "low_depth": 2, "not_walked": 3}
    for rid, hs in read_hits.items():
        st = read_status[rid]
        for h in hs:
            cur = seed_status.get(h.seed)
            new = ("element" if st[0] in ("walked", "absorbed") else st[0], st[1])
            if cur is None or rank.get(st[0], 9) < rank.get({"element": "walked"}.get(cur[0], cur[0]), 9):
                seed_status[h.seed] = new
    if ref is not None:                # what the assembly holds of each element already (a report, never a gate)
        ta = time.time()
        for el in elements:
            el.assembly = ref.held(el.seq, min_identity)
        timing["assembly"] = time.time() - ta
    stats.update(walks=n_walks, elements=len(elements), circular=sum(1 for e in elements if e.topology == "circular"),
                 low_depth_reads=sum(1 for v in read_status.values() if v[0] == "low_depth"),
                 absorbed_reads=sum(1 for v in read_status.values() if v[0] == "absorbed"),
                 seconds_walks=round(time.time() - t1, 1), seconds_total=round(time.time() - t0, 1),
                 **{f"seconds_{k}": round(v, 1) for k, v in timing.items()})
    return Result(seeds, [s for ss in sites.values() for s in ss], elements, seed_status, read_status, read_hits,
                  fragments, stats)


# ---------------------------------------------------------------------------------------------------------------
# what is each element, and where does an unresolved one end (bakta + geNomad through finddel/annotate.py)
# ---------------------------------------------------------------------------------------------------------------
def annotate_result(res: Result, prefix: str, ref_fasta: Optional[str] = None, log=None, **tools) -> None:
    """The elements go through `annotate.annotate_sequences` (the InDel rule set: plasmid / prophage /
    phage_satellite / IS / ICE ...). So do the two kinds of sequence whose element has no end the reads can show:
    the host window around an unresolved site, and a linear walk no junction bounds. geNomad's provirus interval,
    when it holds the seeds, is the element there (`boundary=provirus`); without one the flag stays `unresolved`."""
    from . import annotate as an
    svs, windows = [], {}
    for e in res.elements:
        svs.append(an.SvSeq(e.id, e.id, 1, len(e.seq), "ELEMENT", len(e.seq), 0, "seed_walk_element", e.seq.upper(), {}, "PASS"))
    if ref_fasta:
        with pysam.FastaFile(ref_fasta) as fa:
            for st in res.sites:
                if st.boundary != "unresolved":
                    continue
                lo, hi = max(1, st.start - WINDOW), min(st.contig_len, st.end + WINDOW)
                windows[st.id] = (st, lo)
                svs.append(an.SvSeq(st.id, st.contig, lo, hi, "WINDOW", hi - lo + 1, 0, "reference_window",
                                    fa.fetch(st.contig, lo - 1, hi).upper(), {}, "PASS"))
    svs = [v for v in svs if len(v.seq) >= 200 and not (set(v.seq) - an.VALID_BASES)]
    if not svs:
        return
    an.annotate_sequences(svs, prefix + ".annot.tsv", workdir=prefix + ".annot.work", genes_out=prefix + ".annot.genes.tsv",
                          log=log, **tools)
    import pandas as pd
    tab = pd.read_csv(prefix + ".annot.tsv", sep="\t", dtype=str).fillna("")
    row = {r["sv_id"]: r for _, r in tab.iterrows()}

    def intervals(sv_id):
        out = []
        for part in re.split(r"[;,|]", row[sv_id]["gn_provirus_coords"]) if sv_id in row else ():
            m = re.fullmatch(r"\s*(\d+)-(\d+)\s*", part)
            if m:
                out.append((int(m.group(1)), int(m.group(2))))
        return out
    for e in res.elements:
        if e.id in row:
            e.sv_class = row[e.id]["sv_class"]
            if e.topology == "linear" and e.boundary == "unresolved":
                for a, b in intervals(e.id):
                    e.forms.append((f"{e.id}_{a}_{b}", "provirus_interval", e.seq[a - 1:b], "geNomad provirus interval of the walk"))
                    e.boundary = "provirus"
    for sid, (st, lo) in windows.items():
        for a, b in intervals(sid):
            a, b = lo + a - 1, lo + b - 1
            if a <= st.start and b >= st.end:
                st.boundary, st.element_start, st.element_end = "provirus", a, b


# ---------------------------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------------------------
def _tsv(path: str, header: list, rows: list) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def write_outputs(res: Result, prefix: str, pool=None) -> None:
    by_id = {s.id: s for s in res.seeds}

    def groups(seeds):
        c: dict = {}
        for s in seeds:
            g = by_id[s].group or "-"
            c[g] = c.get(g, 0) + 1
        return ",".join(f"{g}:{n}" for g, n in sorted(c.items(), key=lambda kv: -kv[1]))
    with open(prefix + ".elements.fa", "w") as fh:
        for e in res.elements:
            fh.write(f">{e.id} length={len(e.seq)} topology={e.topology} boundary={e.boundary} seeds={len(e.seeds)}\n{e.seq}\n")
    with open(prefix + ".forms.fa", "w") as fh:
        for e in res.elements:
            for name, kind, seq, note in e.forms:
                fh.write(f">{name} {kind} element={e.id} length={len(seq)} {note}\n{seq}\n")
    with open(prefix + ".fragments.fa", "w") as fh:
        for rid, s in res.fragments.items():
            fh.write(f">{rid} low_depth seeds={','.join(sorted({h.seed for h in res.read_hits[rid]}))}\n{s}\n")
    _tsv(prefix + ".elements.tsv",
         ["element", "length", "topology", "boundary", "stop_left", "stop_right", "host_site", "rounds", "start_read",
          "seed_depth", "reads", "median_depth", "min_depth", "closure_reads", "circ_status", "circ_reads", "id_median",
          "id_min", "n_seeds", "seeds_per_group", "n_seed_reads", "n_junctions", "n_forms", "class", "records",
          "asm_contig", "asm_contig_len", "asm_contig_cover", "asm_contig_identity", "asm_cover", "asm_cover_strain",
          "asm_contigs", "caveat", "note", "seeds"],
         [[e.id, len(e.seq), e.topology, e.boundary, e.stop_l, e.stop_r, e.host_site, e.rounds, e.start_read,
           e.seed_depth, e.n_reads, e.median_depth, e.min_depth, "" if e.closure_reads is None else e.closure_reads,
           e.circ_status, "" if e.circ_reads is None else e.circ_reads, "" if e.id_median is None else e.id_median,
           "" if e.id_min is None else e.id_min, len(e.seeds), groups(e.seeds), len(e.seed_reads), len(e.junctions),
           len(e.forms), e.sv_class, ",".join(e.records),
           *[e.assembly.get(k, "") for k in ("contig", "contig_len", "contig_cover", "contig_identity", "cover",
                                             "cover_strain", "contigs")],
           e.caveat, e.note, ",".join(sorted(e.seeds))] for e in res.elements])
    _tsv(prefix + ".junctions.tsv", ["element", "pos", "side", "kind", "n_reads", "lands", "host", "context_bp", "reads"],
         [[j.element, j.pos, j.side, j.kind, len(j.reads), j.lands, j.host, len(j.context), ",".join(j.reads)]
          for e in res.elements for j in e.junctions])
    _tsv(prefix + ".sites.tsv",
         ["site", "contig", "contig_len", "start", "end", "boundary", "element_start", "element_end", "records",
          "in_insert", "n_seeds", "seeds_per_group", "n_seed_reads", "seeds"],
         [[s.id, s.contig, s.contig_len, s.start, s.end, s.boundary, s.element_start or "", s.element_end or "",
           ",".join(s.records), len(s.insert) if s.insert else "", len(s.seeds), groups(s.seeds), len(s.reads),
           ",".join(sorted(s.seeds))] for s in res.sites])
    site_of = {}
    for s in res.sites:
        for sd in s.seeds:
            site_of.setdefault(sd, []).append(s.id)
    el_of = {}
    for e in res.elements:
        for sd in e.seeds:
            el_of.setdefault(sd, []).append(e.id)
    _tsv(prefix + ".seeds.tsv", ["seed", "group", "length", "status", "where", "elements", "sites", "n_reads"],
         [[s.id, s.group, len(s.seq), *res.seed_status.get(s.id, ("no_reads", "")), ",".join(el_of.get(s.id, [])),
           ",".join(site_of.get(s.id, [])), sum(1 for hs in res.read_hits.values() if any(h.seed == s.id for h in hs))]
          for s in res.seeds])
    _tsv(prefix + ".seed_reads.tsv", ["read", "status", "where", "seeds"],
         [[r, *res.read_status.get(r, ("", "")), ",".join(sorted({h.seed for h in hs}))] for r, hs in res.read_hits.items()])
    _tsv(prefix + ".run.tsv", ["key", "value"], [[k, v] for k, v in res.stats.items()])
    # the reads of every element, once (the format of `finddel extend`'s recruited files)
    rows, wanted = [], {}
    for e in res.elements:
        for rid, d in e.recruited.items():
            rows.append([rid, e.id, "", d["side"], d["round"], d["identity"], d["match_len"], d["full_tip"], d["chosen"], "walk"])
            wanted.setdefault(rid, []).append(e.id)
    _tsv(prefix + ".recruited.tsv", ["read", "site", "allele", "side", "round", "identity", "match_len", "full_tip", "chosen", "source"], rows)
    if pool is not None and wanted:
        get = pool.get if hasattr(pool, "recruit") else (lambda ids: {i: pool[i] for i in ids})
        with open(prefix + ".recruited.fa", "w") as fh:
            ids = sorted(wanted)
            for i in range(0, len(ids), 500):
                for rid, s in get(ids[i:i + 500]).items():
                    fh.write(f">{rid} sites={';'.join(wanted[rid])}\n{s}\n")
