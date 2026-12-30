"""Read pool with minimizer-index recruitment for insertion extension.

The read pool is, by rule, ALL reads of the sample (raw fastq); the BAM's unmapped reads are only a
fallback when no fastq is available. The reads are written once to a FASTA and indexed once with
minimap2 (mappy). The pool is the *reference*; a seed tip is the *query*: mapping a 5 kb tip returns
exactly the reads sharing enough minimizers with it, in milliseconds, independent of pool size.
Sequences are fetched on demand from the FASTA (pysam.FastaFile) instead of being held in memory.

Low-memory mode (`low_mem=True`, CLI `--low-mem`): the whole-pool index (~100 GB RAM on a 42 GB
pool) is never built. Instead a small CANDIDATE subpool (candidates.fa in `cand_dir`) carries a
mappy index with the same parameters, and it is filled by inverting the mapping direction the way
circle.candidate_pool does: the query sequences become a tiny minimap2 target and pool.fa is
STREAMED past it as queries (subprocess, a few GB of RAM whatever the pool size). `prime()` does
one such pass over all seed material before the extension loop; `recruit()` does one more pass
with the current tip as target whenever it would otherwise return nothing (a stalled walk), which
is exactly what recovers the reads that overlap only the novel tail. Recruit *existence* matches
the whole-pool index (COLLECT_MIN over-collects, recruit's own min_match decides on the same
mappy parameters); count-based evidence (carrier_depth, the high-copy brake) can undercount when
a query was never a streaming target - a development approximation, never mechanism evidence.

Provenance and cross-sample sources. Every read has a sample: a sidecar `pool.samples.tsv` next to pool.fa names
the pool's own sample (a read absent from the table is the pool's own, so an old pool directory without the
sidecar keeps working). Other samples' raw reads ("sources") can join a pool for EXTENSION only: a whole index over
30 samples (~110 M reads) is impossible, so each source fastq is streamed once past a tiny target set (this run's
host contigs + its tips, `screen_source`) and the reads that reach into a tip's novel sequence are kept in a
separate `foreign.fa` with its own small mappy index; `recruit()` queries both indexes and merges the hits best
first. A source contributes reads to a target group (one host contig) only when it carries that host's strain
(>= STRAIN_MIN_READS reads at >= STRAIN_MIN_IDENTITY over >= STRAIN_MIN_ALN bp against the group's `host:` targets,
the 2026-10-09 Sacchari-3 rule): otherwise its tip hits are another strain's reads entering at the same element
(M10 / M17's shape) and are discarded with the reason recorded. Foreign reads never vote: `own(rid)` tells the
callers which reads may enter a census; `length_quantile` (the brake window) stays the own pool's.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import Iterable, Optional

import mappy
import pysam

from . import platform
from .confseq import ConfSeq

# minimap2 -P: retain all chains instead of keeping only the primary and secondaries scoring >= 80% of it.
# Recruitment must return EVERY read overlapping the tip, including short 1-2 kb overlaps, so the
# primary/secondary filter would silently drop reads.
MM_F_ALL_CHAINS = 0x800000

# Low-memory streaming collection keeps every pool read with at least this many PAF residue matches
# against a target: deliberately below every recruit min_match in use (500 in carrier_depth / the
# circle test, 1000 in the extension), so the candidate set is a superset and recruit()'s own
# threshold decides, exactly as on the whole-pool index.
COLLECT_MIN = 200
# The refill trigger: every recruit caller puts the novel sequence at the END of its query (the R walk
# directly, the L walk after revcomp, extend.py `seed[-tip_len:]`), so when no eligible candidate hit
# reaches within this many bases of the query's end, the candidate subpool has nothing that can extend
# the walk and the full pool is streamed once before the stall is accepted.
END_SLACK = 100

# The strain test of a cross-sample source (shuai, 2026-10-09, the Sacchari-3 experiment): a source carries the
# host's strain when at least STRAIN_MIN_READS of its reads align to the host at >= STRAIN_MIN_IDENTITY (PAF residue
# matches / block length, minimap2 -c) over >= STRAIN_MIN_ALN target bases. The count is over the group's `host:`
# targets, so its meaning depends on how much host sequence they hold (S3: the whole 1.02 Mb contig).
STRAIN_MIN_READS = 50
STRAIN_MIN_IDENTITY = 0.99
STRAIN_MIN_ALN = 1000


# ---------------------------------------------------------------------- provenance sidecar
def samples_path(fasta: str) -> str:
    """pool.fa -> pool.samples.tsv (read id <TAB> sample [<TAB> original name])."""
    base = fasta[:-3] if fasta.endswith(".fa") else fasta
    return base + ".samples.tsv"


def write_samples_table(fasta: str, sample: str, rows: Optional[dict] = None) -> str:
    """The sidecar: a `#sample` line naming the pool's own sample, then one row per read of ANOTHER sample (none
    for a pool built from one sample, so the file stays one line whatever the pool size)."""
    path = samples_path(fasta)
    with open(path, "w") as out:
        out.write(f"#sample\t{sample}\n")
        for rid, smp in (rows or {}).items():
            out.write(f"{rid}\t{smp}\n")
    return path


def read_samples_table(fasta: str) -> tuple[Optional[str], dict]:
    path = samples_path(fasta)
    default, rows = None, {}
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                f = line.rstrip("\n").split("\t")
                if f[0] == "#sample" and len(f) > 1:
                    default = f[1]
                elif len(f) > 1 and not f[0].startswith("#"):
                    rows[f[0]] = f[1]
    return default, rows


def _require_qualities(rec) -> None:
    """A platform with `confident_q` reads each base's confidence from the read's qualities: a FASTA record has none
    (ValueError), the pool needs FASTQ reads."""
    if rec.quality is None:
        raise ValueError(f"read {rec.name} has no base qualities: platform profile {platform.active().name!r} reads each "
                         "base's confidence from them (`confident_q`), the pool needs FASTQ reads")


# ---------------------------------------------------------------------- confident-base mask (ont)
# On a platform with `confident_q` > 0 (ont: Phred 20) pool.fa carries each read's mask in the CASE of its bases: a base
# of Phred < confident_q is written in lower case (finddel/confseq.py, ladder/reports/ont_pool_confidence_plan_2026-12-12.md
# section 1, option A: no extra bytes, no name join, and the mask survives every copy of the FASTA). The mask is cut with
# the same slice as the bases (end_trim, min_len), so the case follows the base through every copy path. Lower case never
# leaves this module: `ReadPool.get` upper-cases it and hands out a ConfSeq. On a platform without `confident_q` nothing
# here changes a byte of what is written.
CONF_TOKEN = "conf_q"          # the pool.source token of an ont pool: `conf_q=<confident_q>`
no_mask_reads = 0              # reads written to a pool with no per-base qualities (mask unknown = all confident)


def reset_mask_counters() -> None:
    global no_mask_reads
    no_mask_reads = 0


def _count_no_mask(n: int = 1) -> None:
    global no_mask_reads
    no_mask_reads += n


def conf_token() -> str:
    """The pool.source token of the active platform: "" without `confident_q` (the hifi stamp is unchanged)."""
    q = platform.active().confident_q
    return f"\t{CONF_TOKEN}={q}" if q else ""


def pool_seq(seq: str, quals=None) -> str:
    """The sequence as it is written to a pool FASTA. Without `confident_q` the sequence itself. With it: upper case,
    the bases of Phred < `confident_q` in lower case. ``quals`` is the FASTQ quality string (Phred+33), or the Phred
    values of the SAM / BAM record (list, array), in the orientation and over the bases of ``seq`` (the caller cuts
    both alike); None = no qualities: all confident, counted in `no_mask_reads`."""
    q = platform.active().confident_q
    if not q:
        return seq
    import numpy as np
    seq = seq.upper()
    if quals is None or (isinstance(quals, str) and not quals):
        _count_no_mask()
        return seq
    if isinstance(quals, (str, bytes)):
        raw = quals.encode() if isinstance(quals, str) else quals
        ph = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 33
    else:
        ph = np.asarray(quals, dtype=np.int16)
    if len(ph) != len(seq):
        raise ValueError(f"{len(seq)} bases but {len(ph)} base qualities")
    low = ph < q
    if not low.any():
        return seq
    b = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy()
    b[low & (b >= 65) & (b <= 90)] += 32
    return b.tobytes().decode("ascii")


def _cut_quals(rec, end_trim: int):
    """The FASTQ record's quality string over the bases kept after `end_trim` (None for a FASTA record)."""
    if rec.quality is None:
        return None
    return rec.quality[end_trim:len(rec.quality) - end_trim] if end_trim else rec.quality


def target_groups(name: str) -> tuple[str, str]:
    """Target naming: `host:<group>[:...]` is host sequence of one host (contig) and feeds the strain test;
    `tip:<group>[:...]` is a site's material (flank + tail); any other name is a tip of group ""."""
    f = name.split(":")
    if f[0] in ("host", "tip") and len(f) > 1:
        return f[0], f[1]
    return "tip", ""


def target_novel(comment: str, length: int) -> tuple[int, int]:
    """The novel interval [a, b) of a tip target: `novel=a-b`, or the S3 form `flank=N tipside=R|L` (R: flank +
    tail, L: tail + flank), else the whole target. A read is kept only when its alignment reaches into it."""
    comment = comment or ""
    m = re.search(r"novel=(\d+)-(\d+)", comment)
    if m:
        return int(m.group(1)), int(m.group(2))
    m, side = re.search(r"flank=(\d+)", comment), re.search(r"tipside=([RL])", comment)
    if m and side:
        n = int(m.group(1))
        return (n, length) if side.group(1) == "R" else (0, max(0, length - n))
    return 0, length


def _read_targets(targets_fa: str) -> list[tuple[str, str, str]]:
    with pysam.FastxFile(targets_fa) as fh:
        return [(r.name, r.comment or "", r.sequence) for r in fh]


def _target_key(name: str, seq: str) -> str:
    return hashlib.sha1(f"{name}\n{seq}".encode()).hexdigest()


def _fetch_reads(fastq: str, names: set, out_fa: str, comment_of: dict, min_len: int, n_threads: int,
                 method: str) -> int:
    """Second pass over the source: the sequences of the kept reads, written as FASTA with `groups=` comments."""
    n = 0
    with open(out_fa, "w") as out:
        if not names:
            return 0
        if method == "pigz":
            # the fastest measured (1.1 GB gz: 29 s against 56-65 s seqkit grep, 69 s pysam; pigz -dc alone 27 s):
            # pigz decompresses, a plain 4-line FASTQ parse keeps the named reads
            dec = subprocess.Popen(["pigz", "-dc", "-p", str(max(1, n_threads)), fastq], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True, bufsize=1 << 20)
            try:
                it = iter(dec.stdout)
                for head in it:
                    # review L3: a record cut short is an error naming the file, not a bare StopIteration
                    seq, plus, qual = (next(it, None) for _ in range(3))
                    if qual is None:
                        raise RuntimeError(f"{fastq}: truncated FASTQ record after {head.strip()}")
                    seq = seq.rstrip("\n")
                    if head[0] != "@" or plus[0] != "+":
                        raise RuntimeError(f"{fastq} is not a 4-line FASTQ: use fetch='pysam'")
                    name = head[1:].split(None, 1)[0]
                    if name in names and len(seq) >= min_len:
                        out.write(f">{name} {comment_of[name]}\n{pool_seq(seq, qual.rstrip(chr(10)))}\n"); n += 1
            except BaseException:
                dec.kill()
                dec.wait()
                raise
            if dec.wait() != 0:
                raise RuntimeError(f"pigz failed on {fastq}")
        elif method == "seqkit":
            lst, tmp = out_fa + ".names", out_fa + ".seqkit.tmp"
            with open(lst, "w") as fh:
                fh.write("".join(f"{x}\n" for x in sorted(names)))
            try:
                r = subprocess.run(["seqkit", "grep", "-j", str(max(1, n_threads)), "-f", lst, "-o", tmp, fastq],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if r.returncode != 0:
                    raise RuntimeError(f"seqkit grep failed on {fastq}")
                with pysam.FastxFile(tmp) as fq:          # fastq or (wrapped) fasta, whatever the source was
                    for rec in fq:
                        if rec.name in names and len(rec.sequence) >= min_len:
                            out.write(f">{rec.name} {comment_of[rec.name]}\n{pool_seq(rec.sequence, rec.quality)}\n"); n += 1
            finally:                                      # review L3: no temp files left behind on an error
                for f_ in (lst, tmp):
                    if os.path.exists(f_):
                        os.remove(f_)
        else:
            with pysam.FastxFile(fastq) as fq:
                for rec in fq:
                    if rec.name in names and len(rec.sequence) >= min_len:
                        out.write(f">{rec.name} {comment_of[rec.name]}\n{pool_seq(rec.sequence, rec.quality)}\n"); n += 1
    return n


def _default_fetch(fastq: str) -> str:
    """pigz + a 4-line FASTQ parse for a gzipped FASTQ (the HiFi delivery format), pysam for anything else."""
    if fastq.endswith((".fq.gz", ".fastq.gz")) and shutil.which("pigz"):
        with pysam.FastxFile(fastq) as fh:
            rec = next(iter(fh), None)
        if rec is None or rec.quality:                          # a FASTQ (or empty)
            return "pigz"
    return "pysam"


def screen_source(sample: str, fastq: str, targets_fa: str, out_dir: str, n_threads: int = 4, min_len: int = 500,
                  skip_names: Iterable[str] = (), strain_min_reads: int = STRAIN_MIN_READS,
                  strain_cache: Optional[dict] = None, fetch: Optional[str] = None) -> dict:
    """ONE streaming pass of a source sample's raw reads past `targets_fa` (`pigz -dc fastq | minimap2 -x map-hifi
    -c -P targets -`, a few GB of RAM whatever the fastq size), then one fetch pass for the kept reads.
    Writes <out_dir>/<sample>.fa (original read names, comment `groups=g1,g2`) and <out_dir>/<sample>.paf.summary.

    Per target group: the strain test over its `host:` targets (reads counted in `strain_cache[group]` by earlier
    passes count too); a read is kept when it has >= COLLECT_MIN residue matches to a tip of a group that passed AND
    its alignment covers >= COLLECT_MIN bases of that tip's novel interval (a read touching only the flank is a host
    read: it could vote, never extend). Reads in `skip_names` (already held) are not fetched again.
    Returns the summary dict (+ `strain_names`: the read names of each group's strain evidence, for the cache)."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    targets = {name: (target_groups(name), target_novel(cmt, len(seq))) for name, cmt, seq in _read_targets(targets_fa)}
    tip_groups = {kg[1] for (kg, _) in targets.values() if kg[0] == "tip"}
    host_groups = {kg[1] for (kg, _) in targets.values() if kg[0] == "host"}
    strain = {g: set(v) for g, v in (strain_cache or {}).items()}
    for g in host_groups:
        strain.setdefault(g, set())          # a host screened with no strain read is TESTED (and failed)
    tip_hit: dict[str, set] = {}
    hits: set = set()
    log = open(os.path.join(out_dir, f"{sample}.minimap2.log"), "w")
    # -P (all chains), not --secondary=no: host targets and tip flanks share one index, and a read whose host part
    # outscores its tip alignment (long host stretch, short tail, reaching past the tip end: the read a walk needs)
    # would have its tip alignment dropped as a secondary. The pool index keeps all chains for the same reason.
    mm = ["minimap2", "-x", platform.active().map_preset, "-c", "-P", "-t", str(max(1, n_threads)), targets_fa]
    if fastq.endswith(".gz") and shutil.which("pigz"):
        # pigz's decompression threads come out of the run's thread count (review L5: it was a fixed 2)
        dec = subprocess.Popen(["pigz", "-dc", "-p", str(max(1, n_threads // 4)), fastq], stdout=subprocess.PIPE, stderr=log)
        proc = subprocess.Popen(mm + ["-"], stdin=dec.stdout, stdout=subprocess.PIPE, stderr=log, text=True,
                                bufsize=1 << 20)
        dec.stdout.close()
    else:
        dec = None
        proc = subprocess.Popen(mm + [fastq], stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1 << 20)
    try:
        for line in proc.stdout:
            f = line.split("\t", 12)
            if len(f) < 11 or f[5] not in targets:
                continue
            (kind, group), (na, nb) = targets[f[5]]
            q, ts, te, mlen, blen = f[0], int(f[7]), int(f[8]), int(f[9]), int(f[10])
            hits.add(q)
            if kind == "host":
                if blen and mlen / blen >= STRAIN_MIN_IDENTITY and te - ts >= STRAIN_MIN_ALN:
                    strain.setdefault(group, set()).add(q)
            elif mlen >= COLLECT_MIN and min(te, nb) - max(ts, na) >= COLLECT_MIN:
                tip_hit.setdefault(q, set()).add(group)
    except BaseException:                       # review L3: no stray minimap2 / pigz left running on an error
        for p_ in (proc, dec):
            if p_ is not None:
                p_.kill(); p_.wait()
        log.close()
        raise
    rc = proc.wait()
    if dec is not None and dec.wait() != 0:
        rc = rc or 1
    log.close()
    if rc != 0:
        raise RuntimeError(f"screening {fastq} against {targets_fa} failed (see {out_dir}/{sample}.minimap2.log)")
    screen_seconds = time.time() - t0
    groups = {}
    for g in sorted(tip_groups | host_groups):
        n = len(strain.get(g, ()))
        if g not in strain:
            reason = "no host target for the group: strain untested, no reads"
            passed = False
        else:
            passed = n >= strain_min_reads
            reason = (f"strain carried ({n} reads >= {strain_min_reads})" if passed else
                      f"strain not carried ({n} host reads at >= {STRAIN_MIN_IDENTITY} over >= {STRAIN_MIN_ALN} bp, "
                      f"< {strain_min_reads}): its tip hits are another strain's reads, discarded")
        groups[g] = dict(strain_reads=n, passed=passed, reason=reason)
    passed = {g for g, d in groups.items() if d["passed"]}
    skip = set(skip_names)
    keep = {q: sorted(gs & passed) for q, gs in tip_hit.items() if gs & passed and q not in skip}
    discarded = sum(1 for gs in tip_hit.values() if not gs & passed)
    method = fetch or os.environ.get("FINDDEL_FETCH") or _default_fetch(fastq)
    t1 = time.time()
    out_fa = os.path.join(out_dir, f"{sample}.fa")
    kept = _fetch_reads(fastq, set(keep), out_fa, {q: "groups=" + ",".join(g) for q, g in keep.items()},
                        min_len, n_threads, method)
    fetch_seconds = time.time() - t1
    summ = dict(sample=sample, fastq=fastq, targets=targets_fa, hits=len(hits), tip_reads=len(tip_hit),
                discarded_tip_reads=discarded, already_held=sum(1 for q in tip_hit if q in skip), kept=kept,
                fetch=method, screen_seconds=round(screen_seconds, 1), fetch_seconds=round(fetch_seconds, 1),
                groups=groups)
    with open(os.path.join(out_dir, f"{sample}.paf.summary"), "w") as out:
        for k, v in summ.items():
            if k != "groups":
                out.write(f"{k}\t{v}\n")
        for g, d in groups.items():
            out.write(f"group\t{g}\t{d['strain_reads']}\t{int(d['passed'])}\t{d['reason']}\n")
    summ["strain_names"] = {g: sorted(v) for g, v in strain.items()}
    return summ


def detect_end_primer(fastq: str, n_reads: int = 20000, k: int = 20, min_share: float = 0.30, min_len: int = 500,
                      conserved: float = 0.8, margin: int = 4, max_len: int = 100) -> tuple:
    """Does the library carry one sequence on the ends of its reads (an amplification primer)?

    Reads of a sheared, unamplified library begin anywhere, so no terminal k-mer recurs (hotspring_2: the most
    frequent 20-mer starts 2 of 20,000 reads). A library amplified before sequencing (SMART / MDA kits) keeps the
    primer at both ends of every molecule (hotspring_1: AAGCAGTGGTATCAACGCAG starts 16,725 of 20,000 reads and, read
    from the other strand, ends 17,020). Both ends of the first `n_reads` reads (>= `min_len`) are read inward; the
    most frequent terminal `k`-mer shared by > `min_share` of the ends is a primer. Its length is how far the reads
    that carry it agree (the modal base in >= `conserved` of them), and the cut is that length + `margin` (a few
    reads carry the primer one or two bases in). Returns (trim, primer, share): (0, "", share) without a primer."""
    ends = []
    with pysam.FastxFile(fastq) as fq:
        for rec in fq:
            q = rec.sequence
            if len(q) < max(min_len, 2 * max_len):
                continue
            ends.append(q[:max_len].upper())
            ends.append(q[-max_len:].upper().translate(_RC)[::-1])
            if len(ends) >= 2 * n_reads:
                break
    if not ends:
        return 0, "", 0.0
    counts: dict = {}
    for e in ends:
        counts[e[:k]] = counts.get(e[:k], 0) + 1
    top, n_top = max(counts.items(), key=lambda kv: kv[1])
    share = n_top / len(ends)
    if share <= min_share:
        return 0, "", round(share, 4)
    grp = [e for e in ends if e.startswith(top)]
    primer = []
    for i in range(max_len):
        col: dict = {}
        for e in grp:
            col[e[i]] = col.get(e[i], 0) + 1
        base, n_base = max(col.items(), key=lambda kv: kv[1])
        if n_base < conserved * len(grp):
            break
        primer.append(base)
    return len(primer) + margin, "".join(primer), round(share, 4)


# The whole-pool index a process holds for the stages it forks (`finddel run`, pipeline.py): (real path of pool.fa,
# preset) -> Aligner. Every stage of a run opened the pool on its own and read the same .mmi from disk again (38-58 s
# for a 37 GB index, 105-170 s for an 81-177 GB one, four times per genome: more than half of the median genome's
# wall, coral_2_2268_L ~420 of 731 s). A forked stage finds the index here and shares its pages with the parent.
_PRELOADED: dict = {}
# what `ReadPool.get` keeps of the pool's own reads (bases): a walk asks for its tip's recruits round after round
SEQ_CACHE_BASES = 500_000_000


def own_file_offset(path: str) -> int:
    """After a fork, in the child: every descriptor this process holds on `path` is put on an open file description
    of its own, at the offset the inherited one stands at; the number of descriptors moved (0 where the process's
    descriptors cannot be listed, or none is open on the file).

    A descriptor inherited through fork shares its file offset with the parent's and with every sibling's, and a
    fetch is a seek followed by reads: two processes fetching through one offset read each other's positions. The
    index of the handle is not the problem and is not loaded again: opening a pool FASTA of 17.3 million reads a
    second time (pysam.FastaFile: the .fai into a hash, the names and lengths into Python objects) took 53 s and
    4.9 GB, in every worker (humangut_1, 2026-12-06: 5.6 GB of anonymous memory per walk worker). The library's
    buffer was filled from the inherited description, so the new one starts at the same offset: the handle sees
    exactly the file it saw. To be called before the child's first fetch and while the parent, whose handle stays
    on the shared description, fetches nothing (extend's parent only waits for its workers)."""
    import stat
    try:
        target = os.stat(path)
        fds = [int(x) for x in os.listdir("/proc/self/fd")]
    except (OSError, ValueError):
        return 0
    n = 0
    for fd in fds:
        try:
            st = os.fstat(fd)
        except OSError:                          # the descriptor of the listing itself, closed by now
            continue
        if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (target.st_dev, target.st_ino):
            continue
        new = os.open(path, os.O_RDONLY)
        try:
            os.lseek(new, os.lseek(fd, 0, os.SEEK_CUR), os.SEEK_SET)
            os.dup2(new, fd, inheritable=False)
        finally:
            os.close(new)
        n += 1
    return n


def preload_index(fasta: str, preset: Optional[str] = None, n_threads: int = 4) -> "mappy.Aligner":
    """Load (or build) the whole-pool index once and keep it for every later `load_or_build_index` of the same
    pool in this process and in the processes it forks."""
    preset = preset or platform.active().map_preset
    key = (os.path.realpath(fasta), preset)
    if key not in _PRELOADED:
        _PRELOADED[key] = load_or_build_index(fasta, preset=preset, n_threads=n_threads)
    return _PRELOADED[key]


def load_or_build_index(fasta: str, preset: Optional[str] = None, n_threads: int = 4) -> "mappy.Aligner":
    """The whole-pool index, cached as `<fasta>.mmi`. minimap2 opens its index output when the build starts and writes
    the index when the build ends, so a build killed in between (humangut_1 2026-11-16: OUT_OF_MEMORY at 400G) left a
    0-byte or truncated `.mmi` newer than the fasta, and the next run loaded it: mappy reads a 0-byte `.mmi` as an
    index of NO sequence (a truthy Aligner on which every query finds nothing). The build therefore writes to a
    private temporary name and renames it into place only once complete (os.replace, atomic on one file system), so
    the cache name only ever holds a finished index. An index that loads with no sequence is one an older version
    left behind: it is rebuilt, never used."""
    preset = preset or platform.active().map_preset
    held = _PRELOADED.get((os.path.realpath(fasta), preset))
    if held is not None:
        return held
    mmi = fasta + ".mmi"
    opts = dict(preset=preset, n_threads=n_threads, extra_flags=MM_F_ALL_CHAINS, best_n=100000)
    if os.path.exists(mmi) and os.path.getmtime(mmi) >= os.path.getmtime(fasta):
        idx = mappy.Aligner(fn_idx_in=mmi, **opts)
        if idx and idx.n_seq > 0:
            return idx
        print(f"[pool] {mmi} holds no sequence (an interrupted build of an older version): rebuilding", file=sys.stderr)
    tmp = f"{mmi}.tmp.{os.getpid()}"
    try:
        idx = mappy.Aligner(fasta, fn_idx_out=tmp, **opts)
        if not idx or idx.n_seq == 0:
            raise RuntimeError(f"failed to index {fasta}")
        os.replace(tmp, mmi)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return idx


class ReadPool:
    def __init__(self, fasta: str, n_threads: int = 4, preset: Optional[str] = None, low_mem: bool = False,
                 cand_dir: Optional[str] = None, sample: Optional[str] = None):
        self.fasta = fasta
        self.preset = preset or platform.active().map_preset
        self.n_threads = n_threads
        if not os.path.exists(fasta + ".fai"):
            pysam.faidx(fasta)
        self.fa = pysam.FastaFile(fasta)
        self.n = len(self.fa.references)
        self._open_conf()
        self.low_mem = low_mem
        self.recruit_calls = 0
        self.recruit_seconds = 0.0
        self._seq_cache: dict[str, str] = {}
        self._seq_cache_bases = 0
        # provenance: the sidecar names the own sample (absent sidecar or read = own); foreign reads join later
        side_sample, self._own_rows = read_samples_table(fasta)
        self.sample = sample or side_sample or "own"
        # the run's own directory (foreign store default); a shared pool directory may be read-only
        self.workdir = cand_dir or os.path.dirname(os.path.abspath(fasta))
        self._fdir: Optional[str] = None
        self._ffa = None
        self._f_idx = None
        self._f_sample: dict[str, str] = {}
        self._f_orig: dict[tuple[str, str], str] = {}
        self._f_state: dict = {}
        if low_mem:
            # No whole-pool index and no pool.fa.mmi. candidates.fa lives in cand_dir (the run's own
            # workdir when given): a shared pool directory may be read-only, and two contig runs on one
            # pool must not race on one file. An existing candidates.fa is reused (reruns skip refills).
            self.idx = None
            self.index_seconds = 0.0
            self._cand_dir = cand_dir or os.path.dirname(os.path.abspath(fasta))
            os.makedirs(self._cand_dir, exist_ok=True)
            self._cand_fa = os.path.join(self._cand_dir, "candidates.fa")
            self._cand_idx = None
            self._cand_names: set = set()
            self._refilled: set = set()
            self.refills = 0
            self.refill_seconds = 0.0
            if os.path.exists(self._cand_fa) and os.path.getsize(self._cand_fa):
                with open(self._cand_fa) as fh:
                    for line in fh:
                        if line.startswith(">"):
                            self._cand_names.add(line[1:].split()[0])
                self._build_cand_idx()
            return
        t0 = time.time()
        self.idx = load_or_build_index(fasta, preset=preset, n_threads=n_threads)
        self.index_seconds = round(time.time() - t0, 1)

    def _open_conf(self) -> None:
        """Platform profile `confident_q`: a pool directory that holds a `pool.source` stamp must carry this platform's
        `conf_q=<q>` token, i.e. have been written with the mask in the case of its bases. A stamped pool without the
        token (built by an older version or by the hifi profile) holds only upper case: every read would pass as
        all-confident and every bar would silently go back to the raw identity, so it is an error. A pool directory with no stamp (`from_dict`, a hand-made pool.fa, `circle.candidate_pool`) is
        taken as it is: its reads carry no mask unless their case does."""
        q = platform.active().confident_q
        if not q:
            return
        src = os.path.join(os.path.dirname(os.path.abspath(self.fasta)), "pool.source")
        if not os.path.exists(src):
            return
        with open(src) as fh:
            stamp = fh.read()
        if f"{CONF_TOKEN}={q}" not in stamp.split("\n")[0].split("\t"):
            raise RuntimeError(f"read pool {self.fasta} was not written with the confident-base mask ({CONF_TOKEN}={q} is not in "
                               f"{src}): platform profile {platform.active().name!r} reads each base's confidence from the case "
                               "of pool.fa (`confident_q`). The pool was built by an older version or for another platform: "
                               "rebuild it from the FASTQ (`--pool-fastq` into a fresh `--workdir`)")

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_bam(cls, bam_path: str, workdir: str, extra_fastq: Optional[str] = None, n_threads: int = 4,
                 min_len: int = 500, low_mem: bool = False, sample: str = "own") -> "ReadPool":
        """Pool = unmapped reads of the BAM (+ every read of extra_fastq)."""
        os.makedirs(workdir, exist_ok=True)
        fasta = os.path.join(workdir, "pool.fa")
        n = 0
        with open(fasta, "w") as out, pysam.AlignmentFile(bam_path, "rb") as bam:
            for r in bam.fetch(until_eof=True):
                if r.is_unmapped and r.query_sequence and len(r.query_sequence) >= min_len:
                    # an unmapped record keeps its sequence and qualities as read: the mask follows the bases as written
                    out.write(f">{r.query_name}\n{pool_seq(r.query_sequence, r.query_qualities)}\n"); n += 1
            if extra_fastq:
                with pysam.FastxFile(extra_fastq) as fq:
                    for rec in fq:
                        if len(rec.sequence) >= min_len:
                            if platform.active().confident_q:
                                _require_qualities(rec)
                            out.write(f">{rec.name}\n{pool_seq(rec.sequence, rec.quality)}\n"); n += 1
        if n == 0:
            with open(fasta, "a") as out:
                out.write(">__empty__\nACGT\n")
        write_samples_table(fasta, sample)
        if conf_token():        # an ont pool is stamped (the hifi pool of a BAM has no pool.source and keeps none)
            st = os.stat(bam_path)
            with open(os.path.join(workdir, "pool.source"), "w") as fh:
                fh.write(f"{os.path.abspath(bam_path)}\t{st.st_size}\t{int(st.st_mtime)}\t{min_len}\tbam"
                         f"{(chr(9) + os.path.abspath(extra_fastq)) if extra_fastq else ''}{conf_token()}\n")
        return cls(fasta, n_threads=n_threads, low_mem=low_mem, sample=sample)

    @classmethod
    def from_fastq(cls, fastq: str, workdir: str, n_threads: int = 4, min_len: int = 500,
                   low_mem: bool = False, sample: str = "own", end_trim: int = 0) -> "ReadPool":
        """Pool = ALL reads of the sample (shuai's rule: recruit from the whole read pool, not only unmapped reads).
        Accepts fasta/fastq, plain or gzipped. The pool directory is a cache of the fastq (2026-11-04: every stage
        from big-events on asks the reads, through `--pool-fastq <reads> --workdir <dir>`): when `<dir>/pool.fa` was
        built from this fastq (its path, size and mtime in `<dir>/pool.source`) at this `min_len`, it is reused as
        it stands, index included, instead of being rewritten (a rewrite would also invalidate the .mmi).
        `end_trim` (2026-11-15): bases cut from BOTH ends of every read before it enters the pool. A library made
        by amplification leaves its primer on both ends of every read (`detect_end_primer`), and a read whose end
        is primer overlaps no other read end to end: nothing extends (hotspring_1: 1 of 1,114 walk ends grew, 271
        after the cut). The cut is part of the pool's stamp when it is not 0, so pools built before stay valid."""
        os.makedirs(workdir, exist_ok=True)
        fasta = os.path.join(workdir, "pool.fa")
        src = os.path.join(workdir, "pool.source")
        st = os.stat(fastq)
        stamp = f"{os.path.abspath(fastq)}\t{st.st_size}\t{int(st.st_mtime)}\t{min_len}" + (f"\tend_trim={end_trim}" if end_trim else "") + conf_token() + "\n"
        if os.path.exists(fasta) and os.path.exists(src) and open(src).read() == stamp:
            return cls(fasta, n_threads=n_threads, low_mem=low_mem, sample=sample)
        n = 0
        with open(fasta, "w") as out, pysam.FastxFile(fastq) as fq:
            for rec in fq:
                seq = rec.sequence[end_trim:len(rec.sequence) - end_trim] if end_trim else rec.sequence
                if len(seq) >= min_len:
                    if platform.active().confident_q:
                        _require_qualities(rec)
                    out.write(f">{rec.name}\n{pool_seq(seq, _cut_quals(rec, end_trim))}\n"); n += 1
        write_samples_table(fasta, sample)
        for stale in (fasta + ".fai", fasta + ".mmi"):
            if os.path.exists(stale):
                os.remove(stale)
        with open(src, "w") as fh:
            fh.write(stamp)
        return cls(fasta, n_threads=n_threads, low_mem=low_mem, sample=sample)

    @classmethod
    def from_dict(cls, reads: dict[str, str], workdir: str, n_threads: int = 2, low_mem: bool = False,
                  sample: str = "own") -> "ReadPool":
        """Pool from {name: sequence}. The reads carry no qualities (on a platform with `confident_q` they count as
        all-confident)."""
        os.makedirs(workdir, exist_ok=True)
        fasta = os.path.join(workdir, "pool.fa")
        with open(fasta, "w") as out:
            for k, v in reads.items():
                out.write(f">{k}\n{v}\n")
        write_samples_table(fasta, sample)
        return cls(fasta, n_threads=n_threads, low_mem=low_mem, sample=sample)

    # ------------------------------------------------------------------ low-memory candidate subpool
    def _build_cand_idx(self):
        self._cand_idx = mappy.Aligner(self._cand_fa, preset=self.preset, n_threads=self.n_threads,
                                       extra_flags=MM_F_ALL_CHAINS, best_n=100000)
        if not self._cand_idx:
            raise RuntimeError(f"failed to index {self._cand_fa}")

    def _stream_collect(self, target_fa: str) -> int:
        """One minimap2 pass with `target_fa` as the (tiny) target and the WHOLE pool streamed as queries
        (the inverted direction of circle.candidate_pool, but PAF: only names are needed, sequences come
        from pool.fa via faidx). Every pool read with >= COLLECT_MIN residue matches joins candidates.fa;
        the candidate index is rebuilt (seconds). Returns the number of newly collected reads."""
        t0 = time.time()
        proc = subprocess.Popen(["minimap2", "-x", self.preset, "--secondary=no", "-t", str(self.n_threads),
                                 target_fa, self.fasta],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1 << 20)
        new: set = set()
        for line in proc.stdout:
            f = line.split("\t", 11)
            if len(f) > 9 and f[0] not in new and f[0] not in self._cand_names and int(f[9]) >= COLLECT_MIN:
                new.add(f[0])
        if proc.wait() != 0:
            raise RuntimeError(f"minimap2 failed streaming {self.fasta} against {target_fa}")
        if new:
            with open(self._cand_fa, "a") as out:
                for rid in sorted(new):        # deterministic candidates.fa -> deterministic index order
                    out.write(f">{rid}\n{self.fa.fetch(rid)}\n")
            self._cand_names |= new
            self._build_cand_idx()
        self.refills += 1
        self.refill_seconds += time.time() - t0
        return len(new)

    def prime(self, seqs: Iterable[str]) -> int:
        """Low-mem only: one streaming pass over the pool with ALL seed material (tails, exact inserts) as the
        target, so the extension loop starts from a warm candidate subpool. No-op on a whole-pool index."""
        if not self.low_mem:
            return 0
        seqs = [s for s in seqs if s]
        if not seqs:
            return 0
        tfa = os.path.join(self._cand_dir, "targets.fa")
        with open(tfa, "w") as fh:
            for k, s in enumerate(seqs):
                fh.write(f">t{k}\n{s}\n")
        return self._stream_collect(tfa)

    def _refill(self, tip: str) -> bool:
        """The stall-triggered pass: before a recruit that found nothing is accepted as a stall, the tip itself
        becomes a streaming target once, which collects the reads overlapping only the novel tail (the class the
        manual per-contig subpools always missed). Each tip streams at most once (`_refilled`)."""
        if len(tip) < COLLECT_MIN:        # too short to produce a collectible hit
            return False
        key = hashlib.sha1(tip.encode()).hexdigest()
        if key in self._refilled:
            return False
        self._refilled.add(key)
        tfa = os.path.join(self._cand_dir, "refill.fa")
        with open(tfa, "w") as fh:
            fh.write(f">tip\n{tip}\n")
        return self._stream_collect(tfa) > 0

    @staticmethod
    def _hits(idx, tip: str, min_match: int, exclude: Optional[set]) -> tuple[list[tuple[str, int]], bool]:
        """Eligible hits best first, and whether any of them reaches the tip's growth end (END_SLACK)."""
        if idx is None:
            return [], False
        hits = {}; end_covered = False
        for h in idx.map(tip):
            if h.mlen >= min_match and (exclude is None or h.ctg not in exclude):
                hits[h.ctg] = max(hits.get(h.ctg, 0), h.mlen)
                if h.q_en >= len(tip) - END_SLACK:
                    end_covered = True
        return sorted(hits.items(), key=lambda kv: -kv[1]), end_covered

    # ------------------------------------------------------------------ queries
    def recruit(self, tip: str, min_match: int = 1000, max_hits: Optional[int] = None,
                exclude: Optional[set] = None) -> list[tuple[str, int]]:
        """(read id, matching bases) for every read sharing >= min_match matching bases with the tip, best first.
        max_hits None or 0 returns them all: a cap truncated by matching bases can silently drop the carrier's own
        reads inside a shared, high-abundance region (shuai, 2026-09-17). In low-mem mode the tip is mapped against
        the candidate subpool, and when no eligible hit reaches the tip's growth end (nothing there could extend
        the walk) the whole pool is streamed once for this tip before the answer is final."""
        t0 = time.time()
        if self.low_mem:
            out, end_covered = self._hits(self._cand_idx, tip, min_match, exclude)
            if not end_covered and self._refill(tip):
                out, _ = self._hits(self._cand_idx, tip, min_match, exclude)
        else:
            out, _ = self._hits(self.idx, tip, min_match, exclude)
        if self._f_idx is not None:
            # foreign reads extend, so they are recruited like own reads; the stall refill above stays a question
            # about the OWN pool (a foreign read at the tip end must not stop the own pool from being streamed)
            foreign, _ = self._hits(self._f_idx, tip, min_match, exclude)
            if foreign:
                if max_hits:
                    # review L7: a cap holds the own hits first, foreign hits fill the room left (merged by matching
                    # bases before the cut, longer foreign matches pushed own candidates out)
                    out = out[:max_hits]
                    foreign = foreign[:max_hits - len(out)]
                out = sorted(out + foreign, key=lambda kv: -kv[1])        # stable: own first at equal matches
        self.recruit_calls += 1
        self.recruit_seconds += time.time() - t0
        return out[:max_hits] if max_hits else out

    def get(self, read_ids: Iterable[str]) -> dict[str, str]:
        """The reads' sequences. The pool's own reads are kept once fetched (up to SEQ_CACHE_BASES, then the cache
        starts again): a walk asks for the recruits of its tip in every round, mostly the reads of the round before,
        and each fetch is a seek and a read on the pool FASTA (171,000 fetches of ~17,000 reads, 51 s of the 1,187 s
        of extend on hotspring_2_692_L). The foreign store is rewritten when sources join: never kept.

        Platform profile `confident_q` (ont): the FASTA holds the mask in the case of the bases; every read leaves
        here upper-case, as a `ConfSeq` (finddel/confseq.py) whose mask is False where the FASTA had a lower-case base
        (a read with no lower case, or a dict pool, is an all-confident ConfSeq). The cache keeps the ConfSeq with its
        packed mask only (1 bit per base: `drop_cache`); a read with unconfident bases is handed out as a copy that
        shares the packed bits, so the unpacked array a caller's `.mask` makes lives and dies with the caller's copy
        and does not grow the cache by a byte per base. Without `confident_q` the strings come out exactly as the
        FASTA holds them and no ConfSeq is made."""
        out, cache = {}, self._seq_cache
        masked = platform.active().confident_q > 0
        for rid in read_ids:
            if self._f_sample and rid in self._f_sample:
                s = self._ffa.fetch(rid)
                out[rid] = ConfSeq.from_lowercase(s) if masked else s
                continue
            s = cache.get(rid)
            if s is None:
                s = self.fa.fetch(rid)
                if masked:
                    s = ConfSeq.from_lowercase(s)
                    s.drop_cache()
                if self._seq_cache_bases + len(s) > SEQ_CACHE_BASES:
                    cache.clear()
                    self._seq_cache_bases = 0
                cache[rid] = s
                self._seq_cache_bases += len(s)
            out[rid] = s.copy() if masked and s.has_unconfident() else s
        return out

    def reopen(self) -> None:
        """A forked process gets file offsets of its own for the FASTA handles it inherited (`own_file_offset`); the
        handles and their indexes stay. Where the descriptor cannot be found the handle is opened again, index and
        all."""
        if not own_file_offset(self.fasta):
            self.fa = pysam.FastaFile(self.fasta)
        if self._ffa is not None and not own_file_offset(self._f_fa):
            self._ffa = pysam.FastaFile(self._f_fa)

    def sample_of(self, rid: str) -> str:
        """The sample a read came from (a read absent from every table is the pool's own)."""
        return self._f_sample.get(rid) or self._own_rows.get(rid, self.sample)

    def foreign_ids(self) -> set:
        """The ids of every read another sample contributed (empty without sources)."""
        return set(self._f_sample)

    def own(self, rid: str) -> bool:
        """True for a read of the pool's own sample: only these may vote (censuses, closure tests)."""
        return self.sample_of(rid) == self.sample

    def length_quantile(self, q: float = 0.5) -> int:
        """The q-quantile of the pool's read lengths (from the FASTA index); what a tip may ask of a read. The OWN
        pool's reads only: the brake window is a property of the sample's reads, foreign reads never change it."""
        if not hasattr(self, "_lens"):
            self._lens = sorted(self.fa.lengths)
        if not self._lens:
            return 0
        return int(self._lens[min(len(self._lens) - 1, max(0, int(q * len(self._lens))))])

    def stats(self) -> dict:
        d = dict(reads=self.n, index_seconds=self.index_seconds, recruit_calls=self.recruit_calls,
                 recruit_seconds=round(self.recruit_seconds, 2))
        if self.low_mem:
            d.update(mode="low_mem", cand_reads=len(self._cand_names), refills=self.refills,
                     refill_seconds=round(self.refill_seconds, 2))
        if self._fdir is not None:
            src = self._f_state.get("sources", {})
            d.update(foreign_reads=len(self._f_sample), sources=len(src),
                     source_hits={k: v.get("hits", 0) for k, v in src.items()},
                     source_kept={k: v.get("kept", 0) for k, v in src.items()},
                     screen_seconds=round(sum(v.get("seconds", 0.0) for v in src.values()), 1))
        return d

    # ------------------------------------------------------------------ cross-sample sources (foreign reads)
    def _open_foreign(self, workdir: Optional[str]):
        """One foreign store per pool: foreign.fa (+ .fai, own mappy index), foreign.samples.tsv (id, sample,
        original name) and screened.json (per source: target keys streamed, strain evidence, hits, kept, seconds).
        An existing store in the directory is loaded, so a rerun of the same targets streams nothing."""
        d = os.path.abspath(workdir or os.path.join(self.workdir, "foreign"))
        if self._fdir is not None:
            if d != self._fdir:
                raise ValueError(f"pool already has a foreign store in {self._fdir}, not {d}")
            return
        os.makedirs(d, exist_ok=True)
        self._fdir = d
        self._f_fa = os.path.join(d, "foreign.fa")
        self._f_tsv = os.path.join(d, "foreign.samples.tsv")
        self._f_json = os.path.join(d, "screened.json")
        if os.path.exists(self._f_json):
            with open(self._f_json) as fh:
                self._f_state = json.load(fh)
        self._f_state.setdefault("sources", {})
        cq = platform.active().confident_q
        if cq:
            # the foreign store carries the mask in the case of foreign.fa too: a store written without it (an older
            # version, another platform) is refused like a pool without the token (`_open_conf`)
            held = os.path.exists(self._f_tsv) or bool(self._f_state["sources"])
            if held and self._f_state.get(CONF_TOKEN) != cq:
                raise RuntimeError(f"foreign store {d} was not written with the confident-base mask ({CONF_TOKEN}={cq} is "
                                   f"not in its screened.json): platform profile {platform.active().name!r} reads each "
                                   "base's confidence from the case of foreign.fa. Rebuild it (a fresh `--workdir`)")
            self._f_state[CONF_TOKEN] = cq
        if os.path.exists(self._f_tsv):
            with open(self._f_tsv) as fh:
                for line in fh:
                    rid, smp, orig = line.rstrip("\n").split("\t")
                    if rid in self.fa:
                        raise ValueError(f"foreign read {rid} of {d} collides with an own read of {self.fasta}")
                    self._f_sample[rid] = smp
                    self._f_orig[(smp, orig)] = rid
        if self._f_sample:
            self._reopen_foreign()

    def _reopen_foreign(self):
        pysam.faidx(self._f_fa)
        self._ffa = pysam.FastaFile(self._f_fa)
        self._f_idx = mappy.Aligner(self._f_fa, preset=self.preset, n_threads=self.n_threads,
                                    extra_flags=MM_F_ALL_CHAINS, best_n=100000)
        if not self._f_idx:
            raise RuntimeError(f"failed to index {self._f_fa}")

    def index_foreign(self):
        """Rebuild the foreign index after `add_foreign_fasta(..., index=False)` calls (no-op when nothing is stale)."""
        if getattr(self, "_f_stale", False) and self._f_sample:
            self._reopen_foreign()
        self._f_stale = False

    def _save_foreign_state(self):
        tmp = self._f_json + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self._f_state, fh)
        os.replace(tmp, self._f_json)

    def add_foreign_fasta(self, sample: str, fasta: str, groups: Optional[Iterable[str]] = None,
                          workdir: Optional[str] = None, index: bool = True) -> int:
        """Load pre-screened reads of another sample (screen_source's / bench/screen_sources.sh's <sample>.fa).
        `groups`: keep only reads whose `groups=` comment names one of them (a per-contig run of a batch screen).
        Read names are kept verbatim; a name already held by the own pool or another source is renamed
        `<sample>|<name>`; a read of this sample already held is skipped. Returns the number of reads added.
        `index=False`: the foreign index is not rebuilt (loading many files: call `index_foreign()` once at the end;
        rebuilding after every file is quadratic in the store, 2 min for Sacchari-3's 27 sources)."""
        if sample == self.sample:
            raise ValueError(f"source {sample} is the pool's own sample")
        self._open_foreign(workdir)
        want = set(groups) if groups is not None else None
        rows = []
        with open(self._f_fa, "a") as out, pysam.FastxFile(fasta) as fh:
            for rec in fh:
                if want is not None:
                    m = re.search(r"groups=(\S+)", rec.comment or "")
                    if not m or not want & set(m.group(1).split(",")):
                        continue
                if (sample, rec.name) in self._f_orig:
                    continue
                rid = rec.name
                if rid in self.fa or rid in self._f_sample:
                    rid = f"{sample}|{rec.name}"
                    if rid in self.fa or rid in self._f_sample:
                        raise ValueError(f"cannot give {sample}'s read {rec.name} a unique name")
                out.write(f">{rid}\n{rec.sequence}\n")        # verbatim: the case IS the mask (screen_source wrote it)
                if platform.active().confident_q and rec.sequence.isupper():
                    _count_no_mask()                  # a FASTA source, or a read with no unconfident base: mask unknown
                self._f_sample[rid] = sample
                self._f_orig[(sample, rec.name)] = rid
                rows.append(f"{rid}\t{sample}\t{rec.name}\n")
        if rows:
            with open(self._f_tsv, "a") as fh:
                fh.write("".join(rows))
            if index:
                self._reopen_foreign()
            else:
                self._f_stale = True
        src = self._f_state["sources"].setdefault(sample, {})
        src["kept"] = src.get("kept", 0) + len(rows)
        self._save_foreign_state()
        return len(rows)

    def add_sources(self, sources: list[tuple[str, str]], targets_fa: str, workdir: Optional[str] = None,
                    n_threads: Optional[int] = None, min_len: int = 500,
                    strain_min_reads: int = STRAIN_MIN_READS) -> dict:
        """Screen every (sample, fastq) source against `targets_fa` (screen_source) and load what it keeps.
        Incremental: a target (name + sequence) is streamed at most once per source, so a second call with grown
        tips streams only the new tips, and the strain evidence of earlier passes is reused for their groups.
        Returns {sample: {passes, new_targets, hits, kept, groups: {group: {strain_reads, passed, reason}},
        seconds}} for this call; the same counts accumulate in stats()."""
        self._open_foreign(workdir)
        targets = _read_targets(targets_fa)
        keys = {_target_key(n, s): (n, c, s) for n, c, s in targets}
        res = {}
        for sample, fastq in sources:
            if sample == self.sample:
                raise ValueError(f"source {sample} is the pool's own sample")
            st = self._f_state["sources"].setdefault(sample, {})
            screened = set(st.get("targets", []))
            new = [k for k in keys if k not in screened]
            cache = st.get("strain", {})
            r = dict(passes=st.get("passes", 0), new_targets=len(new), hits=0, kept=0, seconds=0.0,
                     groups={g: dict(strain_reads=len(v), passed=len(v) >= strain_min_reads, reason="cached")
                             for g, v in cache.items()})
            if new:
                sdir = os.path.join(self._fdir, "screen")
                os.makedirs(sdir, exist_ok=True)
                tfa = os.path.join(sdir, f"{sample}.targets.fa")
                with open(tfa, "w") as fh:
                    for k in new:
                        n, c, s = keys[k]
                        fh.write(f">{n} {c}\n{s}\n" if c else f">{n}\n{s}\n")
                held = [o for (smp, o) in self._f_orig if smp == sample]
                summ = screen_source(sample, fastq, tfa, sdir, n_threads=n_threads or self.n_threads,
                                     min_len=min_len, skip_names=held, strain_min_reads=strain_min_reads,
                                     strain_cache=cache)
                # a tip whose group had no host evidence is NOT marked screened: its strain was untested, so it
                # streams again once the group's host target arrives
                untested = {g for g, d in summ["groups"].items() if d["reason"].startswith("no host target")}
                done = {k for k in new if target_groups(keys[k][0])[1] not in untested
                        or target_groups(keys[k][0])[0] == "host"}
                # review M5: the reads go into the store FIRST, the targets are recorded as screened after: a kill in
                # between (a cgroup OOM) leaves them unscreened and the rerun streams them again; recorded first, the
                # rerun streamed nothing and the sites stayed open with no reads
                kept = self.add_foreign_fasta(sample, os.path.join(sdir, f"{sample}.fa"), workdir=self._fdir)
                st = self._f_state["sources"][sample]
                st["targets"] = sorted(screened | done)
                st["strain"] = summ["strain_names"]
                st["passes"] = st.get("passes", 0) + 1
                st["hits"] = st.get("hits", 0) + summ["hits"]
                st["seconds"] = st.get("seconds", 0.0) + summ["screen_seconds"] + summ["fetch_seconds"]
                st["fastq"] = fastq
                self._save_foreign_state()
                r.update(passes=st["passes"], hits=summ["hits"], kept=kept, groups=summ["groups"],
                         seconds=round(summ["screen_seconds"] + summ["fetch_seconds"], 1))
            res[sample] = r
        return res


def _same_context(a: str, b: str, min_identity: float = 0.80, min_len: int = 200) -> bool:
    """Two continuations are one context when the shorter aligns inside the longer (edlib, semi-global) within
    1 - min_identity edits per base; both are read in the window's orientation. A context is a PLACE, not a
    sequence: the same place read in related strains diverges (sau_mix_r1_F1_bg0_s2 808646, 2026-11-04: the donor
    SRR19519931 and its 98.15 %-ANI relative SRR19519926 flank the same locus at 0.06-0.07 edits per base, and at
    0.95 they were two contexts, which refused the true 20 kb insertion in full_8638d2e), while unrelated places
    align at 0.45-0.49 edits per base (measured on the same reads). 0.80 lies in that gap: within-species
    divergence on one side, random sequence on the other."""
    import edlib
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    short = short[:min_len * 3]
    if len(short) < min_len:
        return False
    ed = edlib.align(short, long_, mode="HW", task="distance")["editDistance"]
    return ed >= 0 and ed <= (1 - min_identity) * len(short)


def overlap_is_shared(pool, material: str, o_st: int, o_en: int, flank_l: str = "", flank_r: str = "",
                      min_identity: float = 0.95, min_flank: int = 200, min_contexts: int = 2, flank_len: int = 1000,
                      slack: int = 50, max_reads: int = 5000, context_identity: float = 0.80) -> bool:
    """M145 in read form (shuai, 2026-11-04): do the pool's reads carry the overlap of two walks in OTHER contexts?
    Two walks that meet by a suffix-prefix overlap are one molecule only when the sequence they share is the
    molecule's own: an overlap inside an element the metagenome carries at several places is sequence that any two
    molecules carrying the element share (2256_C REP 451295: a 601 bp overlap in a 2.4 kb element with 87 copies in
    the assembly, 2678_C INS 48228 / REP 983293 and 543_C REP 1484906: 1.1-1.4 kb elements with no copy on their
    contig and 8-12 elsewhere, each closed by one read per side). Before 2026-11-04 the copies were counted on the
    whole assembly (`RefIndex.seq_is_shared` over every contig, `copy_idx`); the assembly is no longer an input
    beyond the genome, and the reads hold the copies the assembler never assembled as well.

    `material` is the joined sequence of the two walks (bridge.Bridge.seq), [o_st, o_en) the overlap inside it,
    `flank_l` / `flank_r` the host reference before the R junction and after the L junction (the last / first
    `flank_len` bases are used). Window = flank_l + material + flank_r. Every pool read sharing >= 100 matching bases
    with the window is aligned to it (map-hifi); a read whose best alignment covers >= 90 % of the overlap at
    identity >= `min_identity` and whose alignment ENDS inside the material (within `slack` of its host boundaries)
    while the read goes on for >= `min_flank` unaligned bases beyond that end carries the overlap next to other
    sequence than the joined molecule's: its CONTINUATION (the read beyond the alignment, in the window's
    orientation) names that context. Reads of the joined molecule align through into the host flanks or stop only at
    their own ends; a side without a host flank of >= `min_flank` bases cannot be judged.
    Two readings of a continuation are not another context: the element's own circular form (the continuation is
    the element's other end: an excised prophage, a replicating circle, stress_circle / stress_prophage: the same
    element, not another place), and a continuation that is one of a context already seen (the copies' depth;
    continuations are one context when they align within 1 - `context_identity` = 20 % edits per base: the same
    place in related strains, see `_same_context`).
    SHARED when the element's start is preceded, or its end followed, by >= `min_contexts` (2) DIFFERENT other
    sequences on the SAME side (continuations clustered by `_same_context`): the read form of the assembly count's
    ">= 2 copies" (shuai, 2026-11-04). ONE other copy (a relative's site, a foreign genome's dimer, the host's own
    locus of host-derived cargo) refuses nothing, as one assembled copy did not; a family of copies does. The minimal
    false join, two strains each with one copy, is caught by neither count and is min_support's / WEAK_CLOSURE's.
    Measured with the whole susan pool (42 GB) on the three sites above: 1,646 / 212 / 19 reads of another context
    among 1,816 / 216 / 22 covering the overlap (ladder/reports/C5_pool_blindness.md; the first attempt judged the
    overlap's own boundaries and found nothing: a read of another copy clips at the ELEMENT's edges). The window
    carries the walks' material around the overlap, so the pool index finds the reads even when the overlap alone
    is made of minimizers above the index's occurrence cutoff (2256_C's 601 bp overlap alone has no hit, its 2.4 kb
    material 2,147). `pool` is a ReadPool (recruit / get) or a {read: sequence} dict (every read tested; None = no
    reads). Answers are cached on a ReadPool by the window's digest."""
    o_len = o_en - o_st
    if not material or o_len < 100:
        return False
    A = (flank_l or "")[-flank_len:] if flank_l else ""
    B = (flank_r or "")[:flank_len] if flank_r else ""
    win = A + material + B
    mat_st, mat_en = len(A), len(A) + len(material)
    ov_st, ov_en = mat_st + o_st, mat_st + o_en
    test_l, test_r = len(A) >= min_flank, len(B) >= min_flank
    if not (test_l or test_r):
        return False
    cache = pool.__dict__.setdefault("_context_cache", {}) if hasattr(pool, "recruit") else None
    key = (hashlib.blake2b(win.encode(), digest_size=20).digest(), o_st, o_en, min_identity, min_contexts)
    if cache is not None and key in cache:
        return cache[key]
    if hasattr(pool, "recruit"):
        ids = [rid for rid, _ in pool.recruit(win, min_match=100, max_hits=None)][:max_reads]
        seqs = pool.get(ids) if ids else {}
    else:
        seqs = dict(pool or {})
    al = mappy.Aligner(seq=win, preset=platform.active().map_preset, n_threads=1)
    # the element's own circular junction: its last and first 1.5 kb joined; a read crossing the join is the circle
    ring = material[-1500:] + material[:1500]
    circ = mappy.Aligner(seq=ring, preset=platform.active().map_preset, n_threads=1) if len(material) >= 400 else None
    rc = lambda x: x.translate(_RC)[::-1]
    contexts = {"L": [], "R": []}          # representative continuations per side
    found = False
    for rid, rs in seqs.items():
        best = None
        for h in al.map(rs):
            if (h.mlen / max(h.blen, 1) >= min_identity and min(h.r_en, ov_en) - max(h.r_st, ov_st) >= 0.9 * o_len
                    and (best is None or h.mlen > best.mlen)):
                best = h
        if best is None:
            continue
        fwd = best.strand == 1
        beyond_r = (len(rs) - best.q_en) if fwd else best.q_st
        beyond_l = best.q_st if fwd else (len(rs) - best.q_en)
        sides = []
        if test_l and mat_st - slack <= best.r_st <= mat_en and beyond_l >= min_flank:
            sides.append(("L", rs[max(0, best.q_st - 3 * min_flank):best.q_st] if fwd else rc(rs[best.q_en:best.q_en + 3 * min_flank])))
        if test_r and mat_st <= best.r_en <= mat_en + slack and beyond_r >= min_flank:
            sides.append(("R", rs[best.q_en:best.q_en + 3 * min_flank] if fwd else rc(rs[max(0, best.q_st - 3 * min_flank):best.q_st])))
        if not sides:
            continue
        if circ is not None and any(h.r_st <= 1500 - min_flank and h.r_en >= 1500 + min_flank
                                    and h.mlen / max(h.blen, 1) >= min_identity for h in circ.map(rs)):
            continue                      # the element's circular form: the same element, not another place
        for side, cont in sides:
            reps = contexts[side]
            if not any(_same_context(cont, r_, min_identity=context_identity) for r_ in reps):
                reps.append(cont)
                if len(reps) >= min_contexts:
                    found = True
                    break
        if found:
            break
    if cache is not None:
        if len(cache) >= 200000:
            cache.clear()
        cache[key] = found
    return found


_RC = str.maketrans("ACGTacgt", "TGCAtgca")


def _main(argv: Optional[list] = None) -> int:
    """`python -m finddel.pool screen ...`: one source sample screened once for a whole batch of targets (the
    worker of bench/screen_sources.sh); per-contig runs then load <out_dir>/<sample>.fa with add_foreign_fasta."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m finddel.pool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("screen", help="screen one source fastq against a target FASTA")
    sc.add_argument("--sample", required=True)
    sc.add_argument("--fastq", required=True)
    sc.add_argument("--targets", required=True, help="host:<group>[:..] and tip:<group>[:..] targets")
    sc.add_argument("--out-dir", required=True)
    sc.add_argument("--threads", type=int, default=6)
    sc.add_argument("--min-len", type=int, default=500)
    sc.add_argument("--strain-min-reads", type=int, default=STRAIN_MIN_READS)
    sc.add_argument("--fetch", choices=["pigz", "seqkit", "pysam"], default=None)
    a = ap.parse_args(argv)
    s = screen_source(a.sample, a.fastq, a.targets, a.out_dir, n_threads=a.threads, min_len=a.min_len,
                      strain_min_reads=a.strain_min_reads, fetch=a.fetch)
    ok = ",".join(g for g, d in s["groups"].items() if d["passed"]) or "-"
    print(f"{a.sample}\thits {s['hits']}\ttip_reads {s['tip_reads']}\tkept {s['kept']}\tgroups_passed {ok}\t"
          f"screen {s['screen_seconds']} s\tfetch {s['fetch_seconds']} s ({s['fetch']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
