"""`finddel run`: the whole pipeline on ONE genome, map -> signals -> big-events -> extend -> refine -> vcf.

Every stage is the `finddel <stage>` command itself, run as its own process with the options bench/run_contig.sh
gives it, its output in <out>/logs/<stage>.log. The stages that open the read pool are forks of this process, which
loads the pool index once and holds it for them (`_stage_forked`; --isolate-stages: separate processes). This module
chooses file names and passes options; it reads no alignment and decides nothing about a record, so a run here and
the six commands typed by hand write the same VCF.

Files, prefix <out>/<sample>: .bam (map), .signals.tsv, .candidates.tsv + .ins.fa (big-events), .extended.tsv +
.extended.fa + .ins.fa.partner.fa (extend), .refined.tsv, .finddel.vcf. The read pool (all raw reads, indexed once)
lives in <out>/pool unless --pool names a folder: it is built by big-events when the folder holds no pool.fa and
reused otherwise, so the genomes of one sample share one pool. The raw reads (--reads) are read by the map stage and
by the pool's build only: a run on an existing BAM (--bam) and an existing pool (--pool) needs none
(scripts/run_batch_finddel_slurm.sh, where both were made once per genome and per sample).
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import time

STAGES = ("map", "signals", "big-events", "extend", "refine", "vcf")
POOL_STAGES = ("big-events", "extend", "refine", "vcf")     # the stages that open the read pool
MIN_CLIP = 300          # big-events --min-clip of every pipeline wrapper (bench/run_contig.sh)


def files(a) -> dict:
    """The file names of one run (module docstring)."""
    sample = a.sample or os.path.basename(os.path.abspath(a.out))
    p = os.path.join(a.out, sample)
    return dict(sample=sample, bam=a.bam or p + ".bam", pool=a.pool or os.path.join(a.out, "pool"),
                logs=os.path.join(a.out, "logs"), signals=p + ".signals.tsv", candidates=p + ".candidates.tsv",
                ins=p + ".ins.fa", partner=p + ".ins.fa.partner.fa", extended=p + ".extended.tsv",
                extended_fa=p + ".extended.fa", refined=p + ".refined.tsv", vcf=p + ".finddel.vcf")


def stage_argv(stage: str, a, f: dict, pool_exists: bool, ins_fastas: list) -> list:
    """The `finddel <stage>` arguments of the stage, plus `--platform X` unless X is hifi (the hifi command lines are
    logged and pinned: they stay as they were before the platform profile)."""
    argv = _stage_argv(stage, a, f, pool_exists, ins_fastas)
    plat = getattr(a, "platform", None)
    return argv + ["--platform", plat] if plat and plat != "hifi" else argv


def _stage_argv(stage: str, a, f: dict, pool_exists: bool, ins_fastas: list) -> list:
    """The `finddel <stage>` arguments of one stage. `pool_exists`: the pool folder holds a pool already (reused,
    else big-events builds it from the reads); `ins_fastas`: the insertion FASTAs written so far that hold a
    sequence. vcf reads them all; refine reads big-events' and extend's own (.ins.fa, .extended.fa) and not the
    alternative-contig inserts (.ins.fa.partner.fa), as in bench/run_contig.sh, the route every regression tier
    runs."""
    t, ms = str(a.threads), str(a.min_support)
    low = ["--low-mem"] if a.low_mem else []
    ins = [x for fa in ins_fastas if stage != "refine" or fa != f["partner"] for x in ("--ins-fasta", fa)]
    if stage == "map":
        return ["map", "--ref", a.ref, "--reads", a.reads, "--threads", t, "--min-identity", str(a.min_identity),
                "-o", f["bam"]]
    if stage == "signals":
        return ["signals", f["bam"], "--seq", "--ref", a.ref, "--min-identity", str(a.analysis_identity),
                "-o", f["signals"]]
    if stage == "big-events":
        pool = ["--reuse-pool", f["pool"]] if pool_exists else ["--pool-fastq", a.reads, "--workdir", f["pool"]]
        return ["big-events", f["signals"], "--bam", f["bam"], "--ref", a.ref, "--min-size", str(a.min_size),
                "--min-support", ms, "--min-clip", str(MIN_CLIP), "--bridge-fasta", f["ins"], *pool, *low,
                "--threads", t, "-o", f["candidates"]]
    if stage == "extend":
        return ["extend", f["candidates"], f["signals"], "--seeds-fasta", f["ins"], "--bam", f["bam"], "--ref", a.ref,
                "--reuse-pool", f["pool"], *low, "--min-support", ms, "--threads", t,
                "--partner-fasta", f["partner"], "--fasta", f["extended_fa"], "-o", f["extended"]]
    if stage == "refine":
        return ["refine", f["extended"], "--bam", f["bam"], "--ref", a.ref, "--min-identity", str(a.analysis_identity),
                "--min-support", ms, "--threads", t, *ins, "--reuse-pool", f["pool"], *low, "-o", f["refined"]]
    if stage == "vcf":
        return ["vcf", f["refined"], "--ref", a.ref, "--bam", f["bam"], *ins, "--sample", f["sample"],
                "--min-support", ms, "--reuse-pool", f["pool"], *low, "--threads", t, "-o", f["vcf"]]
    raise ValueError(f"no stage {stage!r}")


def _held(path: str) -> bool:
    return os.path.isfile(path) and os.path.getsize(path) > 0


def _vcf_counts(path: str) -> dict:
    """{(SVTYPE, FILTER): records} of a VCF."""
    n: dict = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            c = line.split("\t", 8)
            typ = next((kv[7:] for kv in c[7].split(";") if kv.startswith("SVTYPE=")), "?")
            n[(typ, c[6])] = n.get((typ, c[6]), 0) + 1
    return n


def _stage_forked(argv: list, log: str) -> int:
    """One stage as a FORK of this process (the stage's own `finddel <stage>` entry point, its output appended to
    `log`), so it finds the pool index this process holds (pool._PRELOADED) instead of reading the .mmi again.
    Returns the stage's exit status as a subprocess would give it."""
    import gc
    import io
    import traceback
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        rc = 1
        try:
            fd = os.open(log, os.O_WRONLY | os.O_APPEND)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            os.close(fd)
            sys.stdout = open(1, "w", closefd=False)                    # a file: block-buffered, as a subprocess's
            sys.stderr = open(2, "w", buffering=1, closefd=False)
            from . import cli
            rc = cli.main(argv) or 0
        except SystemExit as e:
            if e.code is not None and not isinstance(e.code, int):
                print(e.code, file=sys.stderr)
            rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        except BaseException:
            traceback.print_exc()
        finally:
            # leave without the parent's exit handlers; what the interpreter's own exit would have flushed is flushed
            try:
                for o in gc.get_objects():
                    if isinstance(o, io.IOBase) and not o.closed:
                        try:
                            o.flush()
                        except Exception:
                            pass
            finally:
                os._exit(rc)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def _release_pool() -> None:
    """Drop the pool index this process held for its stages (a caller that goes on living holds no index)."""
    from . import pool as _pool
    _pool._PRELOADED.clear()


def run(a, out=None) -> int:
    """Run the stages in order; the first one that fails stops the run with its exit status."""
    out = out or sys.stdout
    for what, path in (("--ref", a.ref), ("--reads", a.reads), ("--bam", a.bam)):
        if path and not _held(path):
            print(f"finddel run: {what} {path} not found or empty", file=sys.stderr)
            return 2
    if a.bam:                       # the ont profile reads each alignment's base qualities (`signals.require_quality_evidence`)
        from .signals import require_quality_evidence
        try:
            require_quality_evidence(a.bam, who="finddel run")
        except SystemExit as e:
            print(e, file=sys.stderr)
            return 2
    f = files(a)
    if not a.reads:                 # the reads are the map stage's input and the pool's source, nothing else's
        needs = [w for w, absent in (("the map stage (no --bam)", not a.bam),
                                     (f"the read pool (no pool.fa in {f['pool']})", not _held(os.path.join(f["pool"], "pool.fa"))))
                 if absent]
        if needs:
            print(f"finddel run: --reads is needed for {' and '.join(needs)}", file=sys.stderr)
            return 2
    missing = [x for x in ("minimap2", "samtools", "abpoa", os.environ.get("FINDDEL_TRF", "trf")) if shutil.which(x) is None]
    if missing:
        print(f"finddel run: not on PATH: {', '.join(missing)} (activate the finddel environment, README Installation)",
              file=sys.stderr)
        return 2
    os.makedirs(f["logs"], exist_ok=True)
    if not _held(a.ref + ".fai"):
        subprocess.run(["samtools", "faidx", a.ref], check=True)
    # the stages are this package's own command line, whichever way the package was found (installed or a checkout)
    env = dict(os.environ)
    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = pkg_parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    print(f"Finddel run: sample {f['sample']}, ref {a.ref}, reads {a.reads or '(none: BAM and pool exist)'}, threads {a.threads}", file=out)
    print(f"  BAM identity {a.min_identity}, analysis identity {a.analysis_identity}, min support {a.min_support}, "
          f"min size {a.min_size} bp{', low-memory pool' if a.low_mem else ''}", file=out, flush=True)
    # One pool index for the run: the stages that open the pool are forked from this process once it holds the index
    # (pool.preload_index), so the .mmi is read from disk once, not once per stage. Not with the low-memory pool (it
    # has no whole index), not with --isolate-stages (every stage its own process, as before 2026-12-06).
    share = not a.low_mem and not getattr(a, "isolate_stages", False)
    held = False
    try:
        for stage in STAGES:
            if stage == "map" and a.bam:
                print(f"  {'map':<11} skipped (--bam {a.bam})", file=out, flush=True)
                continue
            pool_exists = _held(os.path.join(f["pool"], "pool.fa"))
            if stage == "big-events" and pool_exists:
                print(f"  {'pool':<11} reused ({f['pool']})", file=out, flush=True)
            if share and stage in POOL_STAGES and pool_exists and not held:
                from . import pool as _pool
                t0 = time.time()
                _pool.preload_index(os.path.join(f["pool"], "pool.fa"), n_threads=a.threads)
                held = True
                print(f"  {'pool index':<11} {time.time() - t0:4.0f} s (held for the stages)", file=out, flush=True)
            argv = stage_argv(stage, a, f, pool_exists, [x for x in (f["ins"], f["extended_fa"], f["partner"]) if _held(x)])
            log = os.path.join(f["logs"], stage + ".log")
            t0 = time.time()
            with open(log, "w") as fh:
                fh.write("$ finddel " + shlex.join(argv) + "\n")
                fh.flush()
                if held and stage in POOL_STAGES:
                    rc = _stage_forked(argv, log)
                else:
                    rc = subprocess.run([sys.executable, "-m", "finddel.cli", *argv], stdout=fh, stderr=subprocess.STDOUT,
                                        env=env).returncode
            if rc != 0:
                with open(log) as fh:
                    tail = fh.readlines()[-8:]
                print(f"finddel run: stage '{stage}' failed (exit {rc}); the end of {log}:\n" + "".join(tail), file=sys.stderr)
                return rc
            print(f"  {stage:<11} {time.time() - t0:4.0f} s", file=out, flush=True)
    finally:
        _release_pool()
    counts = _vcf_counts(f["vcf"])
    print(f"done: {f['vcf']} ({sum(counts.values())} records)", file=out)
    for (typ, flt), n in sorted(counts.items()):
        print(f"  {n} {typ} {flt}", file=out)
    return 0
