"""CRISPR spacers as seeds (`finddel crispr`, shuai 2026-11-15).

A spacer is a piece of the element its host met: the protospacer lies on a phage, a plasmid or another mobile
element. The spacers of a genome's arrays are therefore seeds for `finddel/seedwalk.py`, and the new spacers (the
ones some cells of the population carry and the assembly does not) point at what the population is meeting now.

This file holds what is CRISPR about that: where a spacer copy is the spacer itself (inside an array) and not its
target, the arrays of a genome, the new spacers of its reads, and the tables that say which spacer hits which element.
"""
from __future__ import annotations

import edlib

WORD = 20        # bases beside a spacer copy that are asked for again
SPAN = 150       # ... within this many bases further on (repeat + spacer + repeat is < 150 for every known system)


def _recurs(word: str, window: str, max_ed: int = 2) -> bool:
    if len(word) < WORD or len(window) < len(word):
        return False
    return edlib.align(word, window, mode="HW", task="distance", k=max_ed)["editDistance"] != -1


SHIFT = 6        # a spacer's boundary as an array caller drew it may sit this far inside the repeat or the spacer


def hit_kind(seq: str, start: int, end: int, repeats=()) -> str:
    """array / protospacer / edge for a spacer copy at [start, end) of a read or a contig.

    Inside an array the copy is flanked by the repeat, and the repeat comes again one spacer further on: the WORD
    bases beside the copy recur (<= 2 edits) within SPAN bases on the same side. No repeat sequence is needed, so the
    test also holds for the arrays of genomes nobody assembled (ported from bench/crispr_protospacer_walk.py
    `read_kind`). Two things that test alone missed (infant_27, 2026-11-16: 138 reads of a genome's own array were
    "protospacer" reads, and the array's region a self-targeted site):
    - the boundary between repeat and spacer is the array caller's (and, for a new spacer, the edit-distance
      placement of the repeat in one read): the word is also asked SHIFT bases further out, where it is repeat
      whichever way the boundary was drawn;
    - `repeats`: the repeat sequences of the sample's arrays, when known. A copy with one of them (either strand,
      <= 20 % edits) beside it is in an array whatever the neighbours look like (a degenerate terminal repeat, an
      array at a read's end).
    `edge`: the sequence ends too close on both sides to tell."""
    for sh in (0, SHIFT):
        a, b = start - sh, end + sh
        if a >= WORD and _recurs(seq[a - WORD:a], seq[max(0, a - WORD - SPAN):a - WORD]):
            return "array"
        if b + WORD <= len(seq) and _recurs(seq[b:b + WORD], seq[b + WORD:b + WORD + SPAN]):
            return "array"
    for rep in repeats:
        n = len(rep) + 2 * SHIFT
        k = max(3, int(0.2 * len(rep)))
        for window in (seq[max(0, start - n):start + SHIFT], seq[max(0, end - SHIFT):end + n]):
            if len(window) >= len(rep) and edlib.align(rep, window, mode="HW", task="distance", k=k)["editDistance"] != -1:
                return "array"
    if start - WORD - SPAN < 0 and end + WORD + SPAN > len(seq):
        return "edge"
    return "protospacer"


def keep_protospacer(name: str, seq: str, start: int, end: int, seed: str) -> bool:
    """`seedwalk`'s veto on a seed copy: only a copy outside an array is a target."""
    return hit_kind(seq, start, end) == "protospacer"


def protospacer_veto(arrays: list):
    """The veto of a run that knows its arrays: the repeat of every array of the sample (clean or not, both strands)
    beside the copy, or the copy inside an array's interval on its contig, is the array."""
    reps = sorted({r for a in arrays for r in (a.repeat, revcomp(a.repeat))})
    spans: dict = {}
    for a in arrays:
        spans.setdefault(a.contig, []).append((a.start - 1 - MARGIN, a.end + MARGIN))

    def keep(name: str, seq: str, start: int, end: int, seed: str) -> bool:
        if any(lo <= start and end <= hi for lo, hi in spans.get(name, ())):
            return False
        return hit_kind(seq, start, end, reps) == "protospacer"
    return keep


# ---------------------------------------------------------------------------------------------------------------
# arrays of a genome (minced), the new spacers of its reads, the InDel records in its arrays
# ---------------------------------------------------------------------------------------------------------------
import collections
import os
import re
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional

import pysam

from .extend import revcomp
from .seedwalk import Seed, low_complexity

MINCED = "/shared/software/bin/minced"
FLANK = 300          # bases of the genome beside an array that a read must hold to be read from that end
MARGIN = 100         # an InDel record this close to an array is tested for spacers
MIN_REPEATS = 4      # a clean array (bench/crispr_prophage_reads.py): >= 4 repeats, <= 0.3 of the spacers redundant
MAX_REDUNDANT = 0.3


@dataclass
class Array:
    id: str
    genome: str
    contig: str
    start: int                   # 1-based closed
    end: int
    repeat: str
    units: list                  # [(repeat start, repeat, spacer)]
    redundant: float = 0.0
    status: str = "clean"        # clean / few_repeats / tandem_repeat
    leader: str = ""             # left / right / "" (the end the new spacers are added at)
    reads: dict = field(default_factory=dict)      # side -> number of reads that hold the flank and the array

    @property
    def spacers(self) -> list:
        return [u[2] for u in self.units if u[2]]


@dataclass
class Spacer:
    id: str
    genome: str
    array: str
    seq: str                     # on the strand of the reference
    new: bool
    index: int = 0               # reference spacer: its number from the array's left end; new: its place from `side`
    side: str = ""               # new: the end of the array it was read from
    reads: list = field(default_factory=list)
    flank_identity: Optional[float] = None
    source: str = "reference"    # reference / read / record
    record: str = ""             # the InDel record that holds it
    support: str = ""
    af: str = ""
    status: str = ""


def parse_minced(txt: str) -> list:
    """[(contig, [(repeat start (1-based), repeat, spacer)])] of minced's text output."""
    arrays, contig, cur = [], None, None
    with open(txt) as fh:
        for line in fh:
            m = re.match(r"Sequence '(.+)' \(\d+ bp\)", line)
            if m:
                contig = m.group(1).split()[0]
                continue
            if line.startswith("CRISPR "):
                cur = []
                arrays.append((contig, cur))
                continue
            f = line.split()
            if cur is not None and f and f[0].isdigit() and len(f) >= 2 and re.fullmatch(r"[ACGTN]+", f[1]):
                spacer = f[2] if len(f) > 2 and re.fullmatch(r"[ACGTN]+", f[2]) else ""
                cur.append((int(f[0]), f[1], spacer))
            elif line.startswith("Repeats:"):
                cur = None
    return arrays


def _kmers(s: str, k: int = 8) -> set:
    return {s[i:i + k] for i in range(len(s) - k + 1)}


def redundant_fraction(spacers: list) -> float:
    """Share of the spacers that share half of their 8-mers with another one: a tandem repeat, not an array."""
    if len(spacers) < 2:
        return 0.0
    ks = [_kmers(s) | _kmers(revcomp(s)) for s in spacers]
    return sum(1 for i, a in enumerate(ks)
               if any(i != j and a and len(a & b) >= 0.5 * min(len(a), len(b)) for j, b in enumerate(ks))) / len(spacers)


def _consensus(repeats: list) -> str:
    n = max(len(r) for r in repeats)
    full = [r for r in repeats if len(r) == n]
    return "".join(collections.Counter(col).most_common(1)[0][0] for col in zip(*full))


def find_arrays(genome: str, fasta: str, workdir: str, minced_bin: str = MINCED) -> list:
    """The arrays of a genome. An array is `clean` when it has >= MIN_REPEATS repeats, its spacers are not each
    other's copies and they are not low-complexity: minced reads a microsatellite or a tandem repeat as an array, and
    its "spacers" (CACACA...) match every microsatellite of the sample (hotspring_2: 12 such spacers, 572 unrelated
    reads). Only clean arrays give seeds; the others are listed with the reason."""
    os.makedirs(workdir, exist_ok=True)
    txt = os.path.join(workdir, f"{genome}.minced.txt")
    st = os.stat(fasta)
    stamp = f"{os.path.abspath(fasta)}\t{st.st_size}\t{int(st.st_mtime)}\n"
    if not (os.path.exists(txt) and os.path.exists(txt + ".source") and open(txt + ".source").read() == stamp):
        subprocess.run([minced_bin, fasta, txt + ".tmp"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.replace(txt + ".tmp", txt)
        with open(txt + ".source", "w") as fh:
            fh.write(stamp)
    out = []
    for n, (contig, units) in enumerate(parse_minced(txt), 1):
        if len(units) < 3:
            continue
        a = Array(f"{genome}|a{n}", genome, contig, units[0][0], units[-1][0] + len(units[-1][1]) - 1,
                  _consensus([u[1] for u in units]), units)
        a.redundant = round(redundant_fraction(a.spacers), 3)
        low = sum(1 for s in a.spacers if low_complexity(s))
        if len(units) < MIN_REPEATS:
            a.status = "few_repeats"
        elif a.redundant > MAX_REDUNDANT or low_complexity(a.repeat) or 2 * low >= max(len(a.spacers), 1):
            a.status = "tandem_repeat"
        out.append(a)
    return out


def _hw(query: str, target: str, k: int):
    """Best infix placement of query in target: (edit distance, start, end exclusive) or None."""
    a = edlib.align(query, target, mode="HW", task="locations", k=k)
    if a["editDistance"] < 0 or not a["locations"] or a["locations"][0][0] is None:
        return None
    s, e = a["locations"][0]
    return a["editDistance"], s, e + 1


def walk_array(seq: str, repeat: str, start: int) -> tuple:
    """Spacers of seq from `start` on: consecutive copies of the repeat, the first within 15 bp of start."""
    k = max(4, int(0.2 * len(repeat)))
    spacers, i, prev_end = [], start, None
    while True:
        window = seq[i:i + len(repeat) + (15 if prev_end is None else 75)]
        h = _hw(repeat, window, k)
        if h is None:
            break
        _, s, e = h
        if prev_end is not None:
            gap = i + s - prev_end
            if not 15 <= gap <= 70:
                break
            spacers.append(seq[prev_end:i + s])
        prev_end = i + e
        i = prev_end
    return spacers, (prev_end if prev_end is not None else start)


def locus_reads(bam, contig: str, start: int, end: int) -> dict:
    """{name: whole read, on the strand of the genome at this locus} of every read with a primary or supplementary
    record in contig:start-end (1-based). pysam gives a record's bases on the reference strand of THAT record, so a
    hard-clipped record completed from the read's other record (SA) is turned when the two lie on different strands,
    and of two records at the locus the longer decides."""
    seqs, need = {}, {}
    for r in bam.fetch(contig, max(0, start - 1), end):
        if r.is_secondary or r.query_sequence is None:
            continue
        if not any(op == 5 for op, _ in (r.cigartuples or [])):
            if len(r.query_sequence) > len(seqs.get(r.query_name, "")):
                seqs[r.query_name] = r.query_sequence
        elif r.has_tag("SA"):
            need[r.query_name] = (r.get_tag("SA"), r.is_reverse)
    for name, (sa, reverse) in need.items():
        if name in seqs:
            continue
        for part in sa.rstrip(";").split(";"):
            c, p = part.split(",")[:2]
            for r in bam.fetch(c, max(0, int(p) - 1), int(p) + 1):
                if r.query_name == name and not r.is_secondary and r.query_sequence and \
                        not any(op == 5 for op, _ in (r.cigartuples or [])):
                    seqs[name] = r.query_sequence if r.is_reverse == reverse else revcomp(r.query_sequence)
                    break
            if name in seqs:
                break
    return seqs


def array_reads(reads: dict, chrom: str, a: Array, side: str) -> list:
    """Per read that holds the genome's flank at this end of the array: (read, flank identity over up to 2 kb outside
    the array, spacers from this end inwards). Read from the right end, everything is on the other strand."""
    if side == "left":
        flank, rep, wide = chrom[max(0, a.start - 1 - FLANK):a.start - 1], a.repeat, chrom[max(0, a.start - 1 - 2100):a.start - 1]
    else:
        flank, rep, wide = revcomp(chrom[a.end:a.end + FLANK]), revcomp(a.repeat), revcomp(chrom[a.end:a.end + 2100])
    if len(flank) < 100:
        return []
    k = max(1, int(0.01 * len(flank)))
    out = []
    for name, q in reads.items():
        t = q if side == "left" else revcomp(q)
        h = _hw(flank, t, k)
        if h is None:
            continue
        _, _, fe = h
        spacers, _stop = walk_array(t, rep, max(0, fe - 5))
        if not spacers:
            continue
        ident = None
        part = t[max(0, fe - 2000):fe]
        if len(part) >= 600:
            w = edlib.align(part, wide, mode="HW", task="distance", k=int(0.06 * len(part)))["editDistance"]
            ident = round(1 - w / len(part), 5) if w >= 0 else 0.94
        out.append((name, ident, spacers))
    return out


def read_spacers(a: Array, chrom: str, bam) -> list:
    """The new spacers of an array, from the reads (shuai 2026-11-15: the reads are the default source; a spacer most
    cells lack is in one or two reads and in no InDel record at min support 2). A read that holds the flank of an end
    is read repeat by repeat from that end; a spacer within 2 edits of no reference spacer is new, and new spacers
    within 2 edits of each other are one. One read names a spacer: it is a seed, the element it finds is tested by
    its own reads. Returns Spacer objects on the reference strand."""
    reads = locus_reads(bam, a.contig, a.start - 500, a.end + 500)
    ref = a.spacers
    found: list = []                       # [seq (reference strand), side, index from that side, reads, identities]
    for side in ("left", "right"):
        refs = ref if side == "left" else [revcomp(s) for s in reversed(ref)]
        rows = array_reads(reads, chrom, a, side)
        a.reads[side] = len(rows)
        for name, ident, spacers in rows:
            for i, s in enumerate(spacers, 1):
                if any(abs(len(s) - len(r)) <= 2 and edlib.align(s, r, mode="NW", task="distance", k=2)["editDistance"] != -1 for r in refs):
                    continue
                fwd = s if side == "left" else revcomp(s)
                for f in found:
                    if abs(len(f[0]) - len(fwd)) <= 2 and edlib.align(fwd, f[0], mode="NW", task="distance", k=2)["editDistance"] != -1:
                        f[3].add(name); f[4].append(ident)
                        if f[1] == side:
                            f[2] = min(f[2], i)
                        break
                else:
                    found.append([fwd, side, i, {name}, [ident]])
    out = []
    for n, (seq, side, idx, names, idents) in enumerate(found, 1):
        ids = [x for x in idents if x is not None]
        out.append(Spacer(f"{a.id}|n{n}", a.genome, a.id, seq, True, idx, side, sorted(names),
                          round(statistics.median(ids), 5) if ids else None, "read"))
    # the end the new spacers are added at: a new spacer read as number k from one end of an array of n is at that
    # end when k <= n / 2 and at the other end otherwise (reads that span the array show the far end too)
    other = {"left": "right", "right": "left"}
    ends = collections.Counter(s.side if s.index <= (len(ref) + 1) / 2 else other[s.side] for s in out)
    if ends:
        a.leader = ends.most_common(1)[0][0]
    return out


def read_records(vcf: str) -> list:
    """The records of a Finddel VCF as dicts (contig, pos, end, id, svtype, insert, support, af)."""
    out = []
    with open(vcf) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 8:
                continue
            info = dict(x.split("=", 1) for x in f[7].split(";") if "=" in x)
            alt = f[4]
            insert = alt[1:] if re.fullmatch(r"[ACGTNacgtn]+", alt) and len(alt) > 1 else ""
            out.append(dict(contig=f[0], pos=int(f[1]), end=int(info.get("END", f[1])), id=f[2], svtype=info.get("SVTYPE", ""),
                            insert=insert.upper(), support=info.get("SUPPORT", ""), af=info.get("AF", "")))
    return out


def _find_repeats(seq: str, repeat: str) -> list:
    k = max(3, int(0.15 * len(repeat)))
    hits = sorted((a, b + 1) for a, b in (edlib.align(repeat, seq, mode="HW", task="locations", k=k).get("locations") or [])
                  if a is not None)
    merged = []
    for a, b in hits:
        if merged and a < merged[-1][1] - len(repeat) // 2:
            continue
        merged.append((a, b))
    return merged


def record_spacers(a: Array, chrom: str, rec: dict) -> list:
    """Spacers an INS / REP record adds to the array: between consecutive repeat copies of flank + insert + flank,
    at least half inside the insert (ported from bench/crispr_prophage_screen.py `alt_spacers`)."""
    if rec["svtype"] not in ("INS", "REP") or not rec["insert"] or len(rec["insert"]) > 50000:
        return []
    left, right = chrom[max(0, rec["pos"] - 80):rec["pos"]], chrom[rec["end"]:rec["end"] + 80]
    window = left + rec["insert"] + right
    lo, hi = len(left) - 5, len(left) + len(rec["insert"]) + 5
    best = []
    for strand, rep in (("+", a.repeat), ("-", revcomp(a.repeat))):
        hits = _find_repeats(window, rep)
        got = []
        for (_a0, a1), (b0, _b1) in zip(hits, hits[1:]):
            if 20 <= b0 - a1 <= 60 and min(b0, hi) - max(a1, lo) >= 0.5 * (b0 - a1):
                got.append(window[a1:b0])
        if len(got) > len(best):
            best = got
    return best


def genome_spacers(genome: str, fasta: str, bam_path: Optional[str], vcf: Optional[str], workdir: str,
                   minced_bin: str = MINCED, log=None) -> tuple:
    """(arrays, spacers) of one genome: the reference spacers of its clean arrays, the new spacers of its reads
    (`--bam`, the default source) and what its InDel records say about them (`--vcf`: the record that holds a new
    spacer, with its support and AF; a spacer only a record holds; the reference spacers a deletion removes)."""
    arrays = find_arrays(genome, fasta, workdir, minced_bin)
    spacers = []
    fa = pysam.FastaFile(fasta)
    bam = pysam.AlignmentFile(bam_path) if bam_path else None
    records = read_records(vcf) if vcf else []
    for a in arrays:
        if a.status != "clean":
            continue
        chrom = fa.fetch(a.contig)
        pos = a.start
        refs = []
        for i, (rstart, rep, sp) in enumerate(a.units, 1):
            if sp:
                refs.append(Spacer(f"{a.id}|s{i}", genome, a.id, sp, False, i))
                refs[-1]._span = (rstart + len(rep), rstart + len(rep) + len(sp) - 1)
        new = read_spacers(a, chrom, bam) if bam is not None else []
        for rec in records:
            if rec["contig"] != a.contig or rec["end"] < a.start - MARGIN or rec["pos"] > a.end + MARGIN:
                continue
            for s in record_spacers(a, chrom, rec):
                for n in new:
                    if abs(len(n.seq) - len(s)) <= 2 and edlib.align(s, n.seq, mode="NW", task="distance", k=2)["editDistance"] != -1:
                        n.record, n.support, n.af = rec["id"], rec["support"], rec["af"]
                        break
                else:
                    if not any(edlib.align(s, r.seq, mode="NW", task="distance", k=2)["editDistance"] != -1 for r in refs):
                        new.append(Spacer(f"{a.id}|r{len(new) + 1}", genome, a.id, s, True, 0, "", [], None, "record",
                                          rec["id"], rec["support"], rec["af"]))
            if rec["svtype"] in ("DEL", "REP") and rec["end"] > rec["pos"]:
                for r in refs:
                    lo, hi = r._span
                    if min(hi, rec["end"]) - max(lo, rec["pos"]) + 1 >= 0.5 * (hi - lo + 1):
                        r.status = (r.status + ";" if r.status else "") + f"lost_in:{rec['id']}"
        spacers += refs + new
    for s in spacers:
        if low_complexity(s.seq):
            s.status = (s.status + ";" if s.status else "") + "low_complexity"
    fa.close()
    if bam is not None:
        bam.close()
    (log or (lambda m: print(m, file=sys.stderr)))(
        f"[crispr] {genome}: {sum(1 for a in arrays if a.status == 'clean')} clean arrays of {len(arrays)}, "
        f"{sum(1 for s in spacers if not s.new)} reference spacers, {sum(1 for s in spacers if s.new)} new "
        f"({sum(1 for s in spacers if s.new and s.record)} in an InDel record)")
    return arrays, spacers


# ---------------------------------------------------------------------------------------------------------------
# the run: spacers -> seedwalk -> which spacer hits which element
# ---------------------------------------------------------------------------------------------------------------
def _flanks(seq: str, start: int, end: int, strand: str, n: int = 10) -> tuple:
    """The n bases 5' and 3' of a protospacer at [start, end) of `seq`, read on the strand that matches the spacer
    (the strand a PAM is read on): for a '-' hit the forward flanks are swapped and complemented."""
    up, down = seq[max(0, start - n):start].upper(), seq[end:end + n].upper()
    return (up, down) if strand == "+" else (revcomp(down), revcomp(up))


def spacer_targets(spacers: list, res, genome_contigs: dict, ref_fasta: Optional[str], max_ed: int = 2,
                   repeats=()) -> list:
    """Every spacer on every element (<= max_ed edits, either strand; copies inside an array of the element are
    the spacer itself) and on every reference site its exact copy was found at: rows of the targets table. `up` /
    `down` are the 10 bases 5' / 3' of the protospacer on the spacer's strand. On an element only the best-scoring
    copies of a spacer are listed (edlib), one row per place."""
    rows = []
    fa = pysam.FastaFile(ref_fasta) if ref_fasta else None
    for e in res.elements:
        seq = e.seq + e.seq[:60] if e.topology == "circular" else e.seq
        if not seq:
            continue
        for sp in spacers:
            if len(sp.seq) > len(seq):
                continue
            for strand, q in (("+", sp.seq), ("-", revcomp(sp.seq))):
                al = edlib.align(q, seq, mode="HW", task="locations", k=max_ed)
                if al["editDistance"] < 0:
                    continue
                last = -10 ** 9
                for s, en in sorted(x for x in dict.fromkeys(al["locations"]) if x[0] is not None):
                    en += 1
                    if s >= len(e.seq) or s < last or hit_kind(seq, s, en, repeats) == "array":
                        continue                               # the doubled origin; the same place shifted by an indel
                    last = en
                    up, down = _flanks(seq, s, en, strand)
                    own = any(x.startswith("enters_reference@") and x.split("@", 1)[1].rsplit(":", 1)[0] in genome_contigs.get(sp.genome, ())
                              for x in (e.stop_l, e.stop_r)) or any(j.host.rsplit(":", 1)[0] in genome_contigs.get(sp.genome, ())
                                                                    for j in e.junctions if j.host)
                    rows.append(dict(spacer=sp.id, genome=sp.genome, array=sp.array, new=int(sp.new), target="element",
                                     target_id=e.id, contig="", start=s + 1, end=en, strand=strand, edits=al["editDistance"],
                                     up=up, down=down, element_class=e.sv_class, topology=e.topology, boundary=e.boundary,
                                     records=",".join(e.records), self=int(own)))
    by_id = {sp.id: sp for sp in spacers}
    for st in res.sites:
        for sid, s, en, strand in st.hits:
            sp = by_id.get(sid)
            if sp is None:
                continue
            if st.insert:                                  # positions on the inserted sequence of the record
                up, down = _flanks(st.insert, s - 1, en, strand)
            else:
                lo = max(0, s - 11)
                ctx = fa.fetch(st.contig, lo, min(st.contig_len, en + 10)) if fa is not None else ""
                up, down = _flanks(ctx, s - 1 - lo, en - lo, strand) if ctx else ("", "")
            rows.append(dict(spacer=sp.id, genome=sp.genome, array=sp.array, new=int(sp.new),
                             target="record" if st.insert else "site", target_id=st.id,
                             contig=st.contig, start=s, end=en, strand=strand, edits=0, up=up, down=down, element_class="",
                             topology="", boundary=st.boundary, records=",".join(st.records),
                             self=int(st.contig in genome_contigs.get(sp.genome, ()))))
    if fa is not None:
        fa.close()
    return rows


def run(genomes: list, pool, prefix: str, *, assembly: Optional[str] = None, seeds: str = "new", minced_bin: str = MINCED,
        min_identity: float = 0.99, max_len: int = 200000, min_support: int = 2, threads: int = 1, log=None):
    """genomes: [dict(genome, fa, bam, vcf)] of ONE sample (one pool). Arrays and spacers of every genome, the new
    spacers (`seeds="new"`, the default) or all of them (`"all"`) as seeds of `seedwalk.run`, one seed group per
    genome; then every spacer placed on what was found. Returns (arrays, spacers, seedwalk Result, target rows)."""
    from . import seedwalk as sw
    work = prefix + ".work"
    os.makedirs(work, exist_ok=True)
    arrays, spacers, contigs = [], [], {}
    for g in genomes:
        a, s = genome_spacers(g["genome"], g["fa"], g.get("bam") or None, g.get("vcf") or None, work, minced_bin, log)
        arrays += a; spacers += s
        with pysam.FastaFile(g["fa"]) as fa:
            contigs[g["genome"]] = set(fa.references)
    ref = assembly
    if ref is None:                                   # without the sample's assembly the genomes are the reference
        ref = os.path.join(work, "genomes.fa")
        seen = set()
        with open(ref, "w") as out:
            for g in genomes:
                with pysam.FastxFile(g["fa"]) as fx:
                    for r in fx:
                        if r.name not in seen:
                            seen.add(r.name); out.write(f">{r.name}\n{r.sequence}\n")
        pysam.faidx(ref)
    use = [s for s in spacers if (s.new or seeds == "all") and "low_complexity" not in s.status]
    res = sw.run([Seed(s.id, s.seq, s.genome) for s in use], pool, work, ref_fasta=ref,
                 vcfs=[g["vcf"] for g in genomes if g.get("vcf")], keep=protospacer_veto(arrays), min_identity=min_identity,
                 max_len=max_len, min_support=min_support, threads=threads, log=log)
    for s in spacers:
        st = res.seed_status.get(s.id)
        if st is not None:
            s.status = (s.status + ";" if s.status else "") + st[0]
    rows = spacer_targets(spacers, res, contigs, ref, repeats=sorted({r for a in arrays for r in (a.repeat, revcomp(a.repeat))}))
    return arrays, spacers, res, rows, ref


def write_outputs(prefix: str, arrays: list, spacers: list, res, rows: list, pool=None) -> None:
    from . import seedwalk as sw
    sw.write_outputs(res, prefix, pool)
    sw._tsv(prefix + ".arrays.tsv", ["array", "genome", "contig", "start", "end", "n_repeats", "repeat", "redundant_fraction",
                                     "status", "leader_end", "reads_left", "reads_right"],
            [[a.id, a.genome, a.contig, a.start, a.end, len(a.units), a.repeat, a.redundant, a.status, a.leader,
              a.reads.get("left", ""), a.reads.get("right", "")] for a in arrays])
    found = collections.Counter(r["spacer"] for r in rows)
    sw._tsv(prefix + ".spacers.tsv", ["spacer", "genome", "array", "new", "source", "index", "side", "n_reads", "flank_identity",
                                      "record", "support", "af", "status", "n_targets", "seq", "reads"],
            [[s.id, s.genome, s.array, int(s.new), s.source, s.index, s.side, len(s.reads),
              "" if s.flank_identity is None else s.flank_identity, s.record, s.support, s.af, s.status, found.get(s.id, 0),
              s.seq, ",".join(s.reads)] for s in spacers])
    cols = ["spacer", "genome", "array", "new", "target", "target_id", "contig", "start", "end", "strand", "edits", "up", "down",
            "element_class", "topology", "boundary", "records", "self"]
    sw._tsv(prefix + ".targets.tsv", cols, [[r[c] for c in cols] for r in rows])
    pair: dict = {}
    for r in rows:
        k = (r["genome"], r["target"], r["target_id"])
        d = pair.setdefault(k, dict(spacers=set(), new=set(), boundary=r["boundary"], topology=r["topology"],
                                    element_class=r["element_class"], self=r["self"], records=r["records"]))
        d["spacers"].add(r["spacer"])
        if r["new"]:
            d["new"].add(r["spacer"])
    sw._tsv(prefix + ".host_element.tsv", ["genome", "target", "target_id", "n_spacers", "n_new_spacers", "boundary", "topology",
                                           "element_class", "records", "self", "spacers"],
            [[g, t, tid, len(d["spacers"]), len(d["new"]), d["boundary"], d["topology"], d["element_class"], d["records"], d["self"],
              ",".join(sorted(d["spacers"]))] for (g, t, tid), d in sorted(pair.items(), key=lambda kv: -len(kv[1]["spacers"]))])
