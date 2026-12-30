"""`finddel map`: minimap2 against ONE genome, streamed through an identity filter, sorted BAM.

Non-competitive single-genome mapping (shuai, 2026-11-04; the only mapping Finddel supports): all reads of the
metagenome are mapped to one genome, `--ref`, the FASTA of its contigs. No relative in the reference competes for a
read's primary placement, so a read of this genome (or of a close strain) that carries a structural allele lands
here with its clips and split segments, which is the evidence signals.py reads. Two identity cutoffs: the MAPPING
cutoff (`--min-identity`, default 0.98) decides what is stored in the BAM; the ANALYSIS cutoff (`finddel signals
--min-identity`, default 0.995) decides what counts as evidence. Unmapped records are dropped (the raw fastq is the
read pool for insertion extension, `finddel extend --pool-fastq`).

Secondary alignments are not recorded (`--secondary=no`): inside one genome a secondary is the same read placed in
another copy of a repeat, which would fake deletions / insertions between repeat copies. The evidence rule itself
lives in ONE place, `signals.alignment_ok` (a 0x100 record is never evidence, whatever BAM it sits in); here the
space rule only. The earlier modes - the whole assembly as the mapping target with cross-contig secondaries kept
(2026-09-15) and `--map-contigs` (2026-10-12, a mapref cut from a whole-assembly --ref under the whole dictionary) -
are gone: DESIGN.md "One-genome non-competitive mapping, no secondary alignments (2026-11-04)".
"""
from __future__ import annotations

import shlex
import subprocess
import sys
from typing import Optional

import pysam

from . import platform
from .signals import read_identity, evidence_identity, has_mismatch_evidence


def filter_stream(min_identity: float, out=sys.stdout.buffer) -> tuple[int, int, int]:
    """Read SAM from stdin, write BAM to stdout keeping every mapped record with evidence identity >= min_identity (primary,
    supplementary; a secondary, which `finddel map` does not produce, passes the same way: it is not evidence
    downstream). Unmapped records are dropped. Records without computable identity (no NM tag and no =/X CIGAR) are
    kept and counted (`no_idt`). Returns (kept, dropped, no_idt)."""
    inp = pysam.AlignmentFile("-", "r")
    header = inp.header.to_dict()
    header.setdefault("CO", []).append(f"finddel_min_identity={min_identity}")
    outp = pysam.AlignmentFile("-", "wb", header=header)
    kept = dropped = no_idt = 0
    credit = platform.active().error_credit
    for a in inp:
        if a.is_unmapped:
            dropped += 1; continue
        idt = read_identity(a)
        if credit and a.query_qualities is None:
            raise SystemExit(f"finddel map: platform {platform.active().name!r} needs the reads' base qualities (the map filter "
                             f"reads each alignment's identity with the read's own predicted error), but {a.query_name} has "
                             "none: map FASTQ reads, not FASTA.")
        if platform.active().confident_q and not has_mismatch_evidence(a):
            raise SystemExit(f"finddel map: platform {platform.active().name!r} counts each alignment's identity over its confident "
                             f"bases, which needs the MD tag, but {a.query_name} has none (minimap2 --MD writes it; "
                             "'samtools calmd' adds it).")
        # hifi: idt itself; ont: the identity over the confident bases (0.0 for a record with none: dropped, never "untested")
        idt = evidence_identity(a, idt)
        if idt is None:
            no_idt += 1          # kept, but the filter never saw it
        elif idt < min_identity:
            dropped += 1; continue
        outp.write(a); kept += 1
    outp.close()
    return kept, dropped, no_idt


def run_map(ref: str, reads: str, out_bam: str, threads: int = 8, min_identity: float = 0.98,
            preset: Optional[str] = None, extra: str = "") -> None:
    """`finddel map`: minimap2 (`-Y --MD --secondary=no`) of `reads` against `ref` (one genome), `finddel map-filter`,
    `samtools sort`, index. `preset` None = the active platform profile's."""
    preset = preset or platform.active().map_preset
    cmd = (f"minimap2 -ax {preset} -t {threads} -Y --MD --secondary=no {extra} "
           f"{shlex.quote(ref)} {shlex.quote(reads)} | {shlex.quote(sys.executable)} -m finddel.cli map-filter --min-identity {min_identity} "
           f"| samtools sort -@ {max(1, threads // 2)} -o {shlex.quote(out_bam)} -")
    print("[finddel map] " + cmd, file=sys.stderr)
    subprocess.run(cmd, shell=True, check=True)
    pysam.index(out_bam)
