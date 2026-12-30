"""Command-line entry point: python -m finddel.cli <subcommand>."""
from __future__ import annotations

import argparse
import re
import os
import sys
from collections import Counter

from . import platform
from . import __version__
from .signals import iter_signals, write_signals_tsv
from .confseq import ConfSeq, conf_clip, mask_from_reads, drop_unreadable_end, with_conf_word
from .candidates import load_signals, big_events, contig_lengths_from_bam


def cmd_signals(a: argparse.Namespace) -> int:
    from .signals import check_identity_evidence
    ctgs = None                                     # sample the contigs under analysis, not whatever sorts first
    if a.contigs:
        with open(a.contigs) as fh:
            ctgs = [line.strip() for line in fh if line.strip()]
    elif a.contig:
        ctgs = [a.contig]
    from .signals import require_quality_evidence
    require_quality_evidence(a.bam, contigs=ctgs, who="finddel signals")     # no-op unless the platform reads base qualities (confident_q)
    from .signals import load_sa_identities
    load_sa_identities(a.bam, ctgs)                  # ont: the SA entries read their records' confident identity (before any worker)
    seen, missing = check_identity_evidence(a.bam, contigs=ctgs)
    if seen and missing == seen:
        raise SystemExit("finddel signals: the BAM has no NM tag and M-form CIGARs, so alignment identity "
                         "cannot be computed and every identity filter would silently pass. Regenerate the "
                         "tags with 'samtools calmd -b <bam> <ref.fa>' or remap with 'finddel map'.")
    if missing:
        print(f"[finddel signals] warning: {missing}/{seen} sampled records have no NM tag and no =/X CIGAR; "
              "their identity is untested", file=sys.stderr)
    kw = dict(min_identity=a.min_identity, ref_fasta=a.ref)
    def gen():
        if a.contigs:
            with open(a.contigs) as fh:
                for line in fh:
                    c = line.strip()
                    if c:
                        yield from iter_signals(a.bam, c, None, None, a.min_size, a.min_clip, a.min_mapq,
                                                a.min_aligned, a.min_aligned_frac, **kw)
        else:
            yield from iter_signals(a.bam, a.contig, a.start, a.end, a.min_size, a.min_clip, a.min_mapq,
                                    a.min_aligned, a.min_aligned_frac, **kw)
    sig = gen()
    if a.out:
        n = write_signals_tsv(sig, a.out, with_seq=a.seq, min_identity=a.min_identity)
        print(f"wrote {n} signals to {a.out}", file=sys.stderr)
    else:
        kinds = Counter()
        for s in sig:
            kinds[s.kind] += 1
        for k, v in sorted(kinds.items()):
            print(f"{k}\t{v}")
    return 0


def cmd_big_events(a: argparse.Namespace) -> int:
    import time
    t_stage = time.perf_counter()
    profile = a.profile or os.environ.get("FINDDEL_PROFILE") or None
    if profile:                           # the header; molecules_from_junctions appends the rows per contig
        from .molecules import PROFILE_COLUMNS
        with open(profile, "w") as fh:
            fh.write("\t".join(PROFILE_COLUMNS) + "\n")
    df = load_signals(a.signals_tsv)
    lens = contig_lengths_from_bam(a.bam) if a.bam else {}
    if a.bam:                                        # ont: the read windows judge SA entries (saidentity), loaded before the workers fork
        from .signals import load_sa_identities
        load_sa_identities(a.bam)
    if not a.ref:
        raise SystemExit("big-events: --ref is required (every candidate walk is a haplotype described against it)")
    from .pair import RefIndex
    ref_index = RefIndex(a.ref)          # lazy; shared by the pairing's repeat test and the walks' description
    pool = open_pool(a, a.out + ".pool", tag="[big-events] pool")
    if pool is None:
        print("[big-events] no --pool-fastq / --reuse-pool: the M145 context test (two walks meeting inside sequence the "
              "reads carry in another context) has no reads and refuses nothing", file=sys.stderr)
    out = big_events(df, lens, min_size=a.min_size, min_support=a.min_support, min_clip=a.min_clip,
                     min_clip_support=a.min_clip_support, signals_tsv=a.signals_tsv,
                     bridge_pair_window=a.bridge_pair_window, ref_fasta=a.ref, ref_index=ref_index,
                     fasta_out=a.bridge_fasta, bam_path=a.bam, allele_identity=a.allele_identity,
                     threads=a.threads, profile=profile, pool=pool)
    t_x = time.perf_counter()
    if not a.no_xcontig:
        from .xcontig import links_from_candidates, links_from_tails, resolve
        links = links_from_candidates(out)
        links += links_from_tails(out, a.signals_tsv, ref_index.idx, min_support=a.min_support)
        out = resolve(out, links, a.ref, a.bam, log=lambda m: print(m, file=sys.stderr), fasta_out=a.bridge_fasta)
    if profile:
        from .molecules import _prof_parent_row, write_profile_rows
        write_profile_rows(profile, [_prof_parent_row("#stage", "xcontig", time.perf_counter() - t_x),
                                     _prof_parent_row("#stage", "big_events_total", time.perf_counter() - t_stage)])
    out.to_csv(a.out, sep="\t", index=False)
    print(f"{len(out)} candidate rows -> {a.out}", file=sys.stderr)
    print(out["type"].value_counts().to_string(), file=sys.stderr)
    return 0


# the closure and split-back helpers of `finddel extend` share these row columns with molecules.rows_from_path
_DESCRIBED = ("type", "start", "end", "size", "ins_size", "junction_r", "junction_l", "hap_group", "source",
              "source_strand", "host_derived", "alt_seq", "path", "anchoring", "far_anchor", "closed_by")
NOMINATED = ("tsd", "shared")     # pairs big-events nominated by geometry alone (a REP_PAIR by distance is one too)


def _seeds_from_fasta(path: str) -> tuple:
    """The consensus PARTIAL tails big-events wrote (the extension's seeds, haplotype first) keyed by
    (contig, start, end, side) -> [(first read, tail)], and every other exported sequence by its identity (`alt_seq`,
    M07): the recruitment bait of an exact row."""
    import pysam
    from .vcf_out import _seq_id
    partial, by_id = {}, {}
    if not path or not os.path.exists(path):
        return partial, by_id
    for rec in pysam.FastxFile(path):
        words = (rec.comment or "").split()
        if "PARTIAL" in words:
            kv = dict(w.split("=", 1) for w in words if "=" in w)
            c_, rng_ = rec.name.rsplit(":", 1)
            st_, en_ = (int(x) for x in rng_.split("-"))
            # ont: the mask of the consensus the writer built travels in the `conf=` word (`confseq.conf_word`)
            partial.setdefault((c_, st_, en_, kv.get("side", "")), []).append(
                (kv.get("read", ""), with_conf_word(rec.sequence, kv.get("conf"))))
        elif "REFUSED" not in words:
            by_id[_seq_id(rec.sequence)] = rec.sequence
    return partial, by_id


def _seed_of(recs: list, names, side_tails: dict, with_mask: bool, side: Optional[str] = None) -> str:
    """The seed of one side of a row: the consensus PARTIAL tail big-events wrote for the row's allele (`recs` =
    [(first read, tail)] of the site and side, the one whose read is among the row's `names`, or the only one), else
    the row's longest own tail. With `with_mask` (a platform with `confident_q`, ont) the FASTA tail gets its mask
    back from the row's own tails (`side_tails`, read -> ConfSeq): the file dropped it, and the "consensus" is very
    often one or two reads (`confseq.mask_from_reads` names the mechanism). An own tail already carries its mask."""
    seed = _seed_of_raw(recs, names, side_tails, with_mask, side)
    if with_mask and side in ("R", "L") and platform.active().ragged_ends:
        # ont: the unreadable end of the seed (`confseq.unreadable_end`; the end that runs away from the breakpoint: R =
        # suffix, L = prefix) is not sequence evidence: no statistic over both-confident columns can be decided on a
        # walk tip made of it, so no read could continue the walk (mins f_40k_45k: the 3,664 base seed of one read
        # ended in 746 bases of which 36 % were confident, the walk stopped in round 1 with `no_growth`)
        seed = drop_unreadable_end(seed, side)
    return seed


def _seed_of_raw(recs: list, names, side_tails: dict, with_mask: bool, side: Optional[str] = None) -> str:
    """`_seed_of` before the unreadable end is dropped."""
    own = [s for rid, s in recs if rid in names]
    if own or len(recs) == 1:
        seed = max(own or [recs[0][1]], key=len)
        if not with_mask or isinstance(seed, ConfSeq):
            # a seed whose record carried its mask (`conf=`): the writer built it from the reads that made the
            # consensus, whose windows reach further than the row's own clip tails; the rebuild below is for a record
            # without the word (a file written before it, a consensus the writer had no mask for)
            return seed
        # seed and tails share the breakpoint end (R: both begin there, L: both end there): the anchor of the placement
        ts = list(side_tails.values())
        anchors = [(0, 0) if side == "R" else (len(t), len(seed)) for t in ts] if side in ("R", "L") else None
        return mask_from_reads(seed, ts, anchors=anchors)
    return max(side_tails.values(), key=len) if side_tails else ""


def _cut_tips_note(res, side: Optional[str] = None) -> str:
    """The status text for the private tips a walk dropped (ont, `extend._private_tip`; `res.cut_tips`): '' when none.
    One text for every path that writes a row's status from an ExtendResult (a closure, an unclosed pair, a one-sided
    walk); with `side` only that side's cuts are named (a one-sided row knows its side), without it each cut says its own."""
    cuts = [c for c in getattr(res, "cut_tips", ()) if side is None or c[1] == side]
    if not cuts:
        return ""
    return "private tip dropped: " + "; ".join(
        f"{'' if side else side_ + ' '}{n_} bp of read {d_} in round {rnd_} (walk went on from {w_} bp with read {r_})"
        for rnd_, side_, d_, n_, w_, r_, _x in cuts)


def _nominated(t: str, paired_by: str) -> bool:
    """A pair row big-events made by geometry alone: a REP_PAIR by distance, a target-site-duplication pair (M55), a
    free allele beside a pair that already holds the junction (`shared`). Each is a hypothesis for the walks; two clip
    piles at ONE junction (an INS_PAIR by distance) are one site whatever the walks do."""
    return paired_by in NOMINATED or (t == "REP_PAIR" and paired_by == "distance")


def cross_sample_field(used, pool, crossing=None, crossing_f=None, carrier_depth=None, polish_foreign=()) -> str:
    """INFO CROSS_SAMPLE of a record (part C5, 2026-10-09): '<other-sample reads that contributed>,<their samples>,
    <own reads crossing the meeting window (an overlap closure) or the weakest junction's own carrier depth
    (otherwise)>,<other-sample reads crossing the meeting window, or '.'>', or '' when no other sample's read
    contributed. A foreign read contributes when the walk used it (`used`) or when it placed on the allele in the
    polish while it decided a column no own read covers or crossed the meeting window (`polish_foreign`, review M3:
    a closure whose walk took only own reads but whose CLOSURE_READS or polish rested on other samples' reads printed
    no marker). Own and foreign crossing reads both count as the closure's evidence (CLOSURE_READS = their sum,
    decision 3); this field says who corroborated it. A missing number is '.' (Number=4 Integer, review L1)."""
    f_ = {r for r in used if not pool.own(r)} | set(polish_foreign or ())
    if not f_:
        return ""
    k_ = len({pool.sample_of(r) for r in f_})
    if crossing is None:
        d_ = [v for v in (carrier_depth or {}).values() if v is not None]
        crossing = min(d_) if d_ else "."
    return f"{len(f_)},{k_},{crossing},{'.' if crossing_f is None else crossing_f}"


# what a forked walk worker of `finddel extend` reads (set before the fork): the pool, the reference index, the two
# walk functions of cmd_extend and every site's walk arguments
_EXTEND_FORK: dict = {}


def _extend_worker_init() -> None:
    """A forked walk worker reads the pool and the reference through file offsets of its own: a handle shares its
    offset with the parent's after fork, and two processes reading through one offset corrupt each other's reads.
    The pool keeps its handle and index (`ReadPool.reopen`); the reference is one genome, its handle is opened again."""
    c = _EXTEND_FORK
    c["pool"].reopen()
    if getattr(c["ref"], "_fa", None):
        c["ref"]._fa = None                     # RefIndex reopens its FastaFile on the next fetch


def _extend_worker(key) -> tuple:
    """One site's walk in a worker: (key, ExtendResult, seconds, recruit calls, recruit seconds, what the closure
    of a closed pair walk asks of the pool or None). `key` is a pair row's index, or ("os", index) for a one-sided
    row."""
    import time
    c = _EXTEND_FORK
    pool = c["pool"]
    n0, s0, t1 = pool.recruit_calls, pool.recruit_seconds, time.time()
    if isinstance(key, tuple):
        res, pre = c["walk_os"](key[1], *c["os_args"][key[1]]), None
        sec = time.time() - t1
    else:
        res = c["walk_pair"](key, *c["pair_args"][key])
        sec = time.time() - t1                  # the walk's own time, as the serial loop reports it
        pre = c["pre_closure"](key, res)
    return key, res, sec, pool.recruit_calls - n0, pool.recruit_seconds - s0, pre


def _walks_in_workers(pool, ref, walk_pair, walk_os, pre_closure, pair_args: dict, os_args: dict, threads: int) -> tuple:
    """Every site's walk (`extend_insertion`) in a pool of forked workers: ({row: walk}, {row: walk}, {key: seconds},
    {row: `pre_closure` of its walk}).

    A walk reads the pool, the reference and its own site's tails and seeds, and writes nothing another walk reads,
    so the walks of a contig are independent; `finddel extend` made them one after the other in one process (its
    --threads only loaded the pool index), and the stage was 76 % of a real genome's wall with its time in a few
    genomes of hundreds of sites (humangut_1_557_L: 745 rows, 81,048 s). The workers are forked after the pool index
    is loaded and share its pages; the parent takes the walks in the order of its own loop, so every row, FASTA
    record and log line is written as before. A worker killed by the kernel (out of memory) stops the stage."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from concurrent.futures.process import BrokenProcessPool
    keys = list(pair_args) + [("os", i) for i in os_args]
    for name in ("idx", "all_chains", "scan_idx"):          # the reference's lazy indexes, built once before the fork
        getattr(ref, name, None)
    sys.stdout.flush()
    sys.stderr.flush()
    _EXTEND_FORK.clear()
    _EXTEND_FORK.update(pool=pool, ref=ref, walk_pair=walk_pair, walk_os=walk_os, pre_closure=pre_closure,
                        pair_args=pair_args, os_args=os_args)
    prewalk, prewalk_os, secs, pre = {}, {}, {}, {}
    ex = ProcessPoolExecutor(min(threads, len(keys)), mp_context=multiprocessing.get_context("fork"),
                             initializer=_extend_worker_init)
    try:
        for fut in [ex.submit(_extend_worker, k) for k in keys]:
            try:
                key, res, sec, n_rec, s_rec, pre_ = fut.result()
            except BrokenProcessPool as e:
                raise RuntimeError("extend: a walk worker died (killed by a signal, e.g. out of memory); "
                                   "no output was written") from e
            (prewalk_os if isinstance(key, tuple) else prewalk)[key[1] if isinstance(key, tuple) else key] = res
            secs[key] = sec
            if pre_ is not None:
                pre[key] = pre_
            pool.recruit_calls += n_rec
            pool.recruit_seconds += s_rec
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        _EXTEND_FORK.clear()
    return prewalk, prewalk_os, secs, pre


def cmd_extend(a: argparse.Namespace) -> int:
    """Walk every unbridged pair row (INS_PAIR / REP_PAIR) from big-events' consensus seeds through the read pool.

    Haplotype first (2026-10-05): big-events separates a breakend's reads into alleles and writes each allele's
    consensus tail as a PARTIAL record (`--seeds-fasta`); every pair row has ONE seed per side, and the walks start
    from those. A closed walk is a haplotype like any other: it is described against the reference once
    (haplotype.describe / events_from_path) and its rows replace the pair row (an INS, a REP over the replaced
    interval, a host-derived insertion, several events of one molecule). A walk that walked off into the host stops
    with that host as its far anchor (`extend.walk_off`). A pair big-events nominated by geometry alone that no walk
    joined (no closure, no landing at the partner breakpoint) is the one-sided breakpoints it was made of, each with
    its walked tail and far anchor.

    One-sided rows (CLIP_R_ONLY / CLIP_L_ONLY) are walked too (shuai, 2026-10-09; the 2026-09-17 policy "one-sided
    rows are not extended" was made before walk_off, the high-copy brake and the repeat-seed anchor existed): one walk
    per row (`extend_insertion(..., one_sided=side)`), whose tail replaces the row's. Then every walked one-sided side
    of a contig - those rows, the split-back sides of nominated pairs, the open sides of unclosed pairs - is paired by
    the walks' own closure rule (`_pair_walked_sides`); a one-sided walk never closes by itself."""
    import pysam
    import mappy
    import pandas as pd
    from .extend import extend_insertion
    from .signals import CLIP_L, CLIP_R
    from .candidates import load_candidates, MAX_READ_NAMES, write_partial, _junctions_of, _row_reads, _present_cols
    from .haplotype import FLANK, describe, events_from_path, rows_from_path
    cand = load_candidates(a.candidates)             # name columns str: a numeric contig must match the BAM's
    from .vcf_out import _seq_id                     # M07: a row that exports a sequence records its identity
    for col in ("alt_seq", "paired_by", "shared_free", "far_anchor", "path", "anchoring", "source", "source_strand", "hap_group"):
        if col not in cand.columns:
            cand[col] = ""
        cand[col] = cand[col].astype(object).where(cand[col].notna(), "")
    for col in ("site_id", "allele", "status", "reads"):
        if col in cand.columns:
            cand[col] = cand[col].astype(object).where(cand[col].notna(), "")
    todo = cand[cand["type"].isin(["INS_PAIR", "REP_PAIR"]) & (cand.edge == 0) & (cand.support >= a.min_support)]
    # one-sided breakpoints are walked (2026-10-09); every read a walk recruited is saved with the others (shuai,
    # 2026-09-17: every recruited read goes to <out>.recruited.fa so review never needs the pool)
    one_sided = cand[cand["type"].isin(["CLIP_R_ONLY", "CLIP_L_ONLY"]) & (cand.edge == 0) & (cand.support >= a.min_support)]
    exact = cand[cand["type"].isin(["INS", "REP", "DUP"]) & (cand.edge == 0) & (cand.support >= a.min_support)]
    seeds_fa = a.seeds_fasta or ""
    partial, by_id = _seeds_from_fasta(seeds_fa)
    if seeds_fa:
        print(f"seeds: {sum(len(v) for v in partial.values())} consensus PARTIAL tail(s), {len(by_id)} exported sequence(s) from {seeds_fa}",
              file=sys.stderr)
    # partner (alternative-contig) insert sequences: evidence to compare the read-assembled insert against
    import glob
    partner_fa = a.partner_fasta or next(iter(glob.glob(os.path.join(os.path.dirname(os.path.abspath(a.candidates)), "*.ins.fa.partner.fa"))), "")
    partner_seqs = {}
    if "partner_match" not in cand.columns:
        cand["partner_match"] = ""
    if partner_fa and os.path.exists(partner_fa):
        for rec in pysam.FastxFile(partner_fa):
            c_, rng_ = rec.name.rsplit(":", 1)
            partner_seqs.setdefault(c_, []).append((int(rng_.split("-")[0]), rec.sequence))
        print(f"partner inserts: {sum(len(v) for v in partner_seqs.values())} from {partner_fa}", file=sys.stderr)

    def _partner_match(c_, st_, seq):
        """(identity, covered fraction) of the assembled insert against the partner insert at this site, or None."""
        best = None
        for s_, pseq in partner_seqs.get(c_, []):
            if abs(s_ - st_) <= 1000:
                al = mappy.Aligner(seq=pseq, preset=platform.active().map_preset)
                for h in al.map(seq):
                    idt = h.mlen / max(h.blen, 1); cov = (h.q_en - h.q_st) / max(min(len(seq), len(pseq)), 1)
                    if best is None or cov * idt > best[0] * best[1]:
                        best = (round(idt, 4), round(min(cov, 1.0), 3))
        return best
    if not len(todo) and not len(one_sided) and not len(exact):
        print("no unbridged INS_PAIR candidates", file=sys.stderr)
        cand.to_csv(a.out, sep="\t", index=False)
        return 0
    # cross-sample recruitment (part C, 2026-10-09): other samples' reads extend, never vote
    xs_live = bool(getattr(a, "pool_sources", None))
    xs_on = xs_live or bool(getattr(a, "foreign_hits", None))
    if xs_on and a.legacy_pool:
        raise SystemExit("finddel extend: --pool-sources / --foreign-hits need the indexed pool (not --legacy-pool)")
    if xs_live and not a.ref:
        raise SystemExit("finddel extend: --pool-sources needs --ref (the host contigs are the sources' strain test)")
    if xs_on:
        cand["cross_sample"] = ""
    # read pool: unmapped reads (+ optional fastq), indexed once with minimap2 unless --legacy-pool
    import time
    t0 = time.time()
    if getattr(a, "cross_sample_targets", None):
        if not a.ref:
            raise SystemExit("finddel extend --cross-sample-targets needs --ref")
        pool = {}            # targets only: no walk, no pool
        workdir = a.workdir or (a.out + ".pool")
    elif a.legacy_pool:
        pool = {}
        with pysam.AlignmentFile(a.bam, "rb") as bam:
            for r in bam.fetch(until_eof=True):
                if r.is_unmapped and r.query_sequence:
                    pool[r.query_name] = r.query_sequence
        print(f"pool: {len(pool)} unmapped reads (legacy, full alignment each round)", file=sys.stderr)
    else:
        workdir = a.workdir or (a.out + ".pool")
        lm = getattr(a, "low_mem", False)
        # rule: recruit from ALL reads of the sample (--pool-fastq), or a pool an earlier stage built (--reuse-pool)
        pool = open_pool(a, workdir, fastq_sample=a.sample or "own", reuse_sample=a.sample)
        if pool is None:
            from .pool import ReadPool
            pool = ReadPool.from_bam(a.bam, workdir, n_threads=a.threads, low_mem=lm, sample=a.sample or "own")
            print(f"pool: {pool.n} unmapped reads (fallback, no --pool-fastq) indexed in {pool.index_seconds}s ({workdir})", file=sys.stderr)
    sites = {i: (r.contig, int(r.start), int(r.end)) for i, r in todo.iterrows()}
    sites.update({i: (r.contig, int(r.start), int(r.end)) for i, r in one_sided.iterrows()})
    tails = {i: ({}, {}) for i in sites}
    # the site's own reads' clipped tails (the walks' site reads; the seed when big-events wrote no consensus): a
    # row's reads, or the clips at its exact junctions when its read list is capped (round 18: a window took the
    # next junction's tails)
    site_reads = {i: _row_reads(cand.at[i, "reads"] if "reads" in cand.columns else "") for i in sites}
    has_j = "junction_r" in cand.columns and "junction_l" in cand.columns
    site_junc = {i: _junctions_of(str(cand.at[i, "type"]), st_, en_, cand.at[i, "junction_r"] if has_j else None,
                                  cand.at[i, "junction_l"] if has_j else None) for i, (c_, st_, en_) in sites.items()}
    # M55 (2026-10-04, the prophage set): a direct repeat at an insertion's two ends - an att core or a target-site
    # duplication O, the carrier reading hl O body O hr - puts the L junction |O| bp BEFORE the R junction, and a
    # pair row's END is the R junction. Every L-side consumer (the L carrier probe, the L tail trim, a repeat seed's
    # L anchor, the host flank right of the insert) takes `l_ref` = the base before the L reads re-enter, which is
    # END for every row without such a repeat. O itself is part of the inserted haplotype: both seeds are trimmed
    # where the reads align, after the first O (R) and before the second (L), so the walks assemble the body alone
    # and the allele written after the R junction is body + O (`tsd_core`).
    l_ref, tsd_core = {}, {}
    for i, (c_, st_, en_) in sites.items():
        jr_, jl_ = site_junc[i]
        t_ = str(cand.at[i, "type"])
        l_ref[i] = jl_ - 1 if t_ in ("INS_PAIR", "REP_PAIR") and jl_ is not None else en_
        tsd_core[i] = (jr_, jl_) if t_ == "INS_PAIR" and jr_ is not None and jl_ is not None and jl_ <= jr_ else None
    # platform `confident_q` (ont): the tail carries the mask of its confident bases (signals.tsv column clip_conf, the
    # exact bases of clip_seq) as a ConfSeq; on hifi the column is absent and the tail stays a plain str
    with_mask = platform.active().confident_q > 0
    tail_cols = _present_cols(a.signals_tsv, ["contig", "pos", "kind", "read_id", "clip_seq"] + (["clip_conf"] if with_mask else []))
    if with_mask and "clip_seq" in tail_cols and "clip_conf" not in tail_cols:
        # a signals table written without the mask (by an older build, or with another --platform) would be read as
        # all confident and every bar would silently go back to the observed identity (the pool has the same guard:
        # its `conf_q` stamp)
        sys.exit(f"finddel extend --platform {platform.active().name}: {a.signals_tsv} has clip_seq but no clip_conf column "
                 f"(the confident-base mask of the tails); rerun `finddel signals --platform {platform.active().name}`")
    by_contig = {}
    for i, (c, st, en) in sites.items():
        by_contig.setdefault(c, []).append(i)
    for chunk in pd.read_csv(a.signals_tsv, sep="\t", usecols=tail_cols,
                             dtype={"contig": str, "kind": str, "read_id": str, "clip_seq": str, "clip_conf": str}, chunksize=200000):
        chunk = chunk[chunk.kind.isin([CLIP_L, CLIP_R]) & chunk.contig.isin(by_contig)]
        for row in chunk.itertuples(index=False):
            if not isinstance(row.clip_seq, str):
                continue
            for i in by_contig[row.contig]:
                c, st, en = sites[i]
                names, complete = site_reads[i]
                jr, jl = site_junc[i]
                own = row.read_id in names
                if row.kind == CLIP_R and abs(row.pos - st) <= 1000 and (own or (not complete and jr is not None and row.pos == jr)):
                    side = 0
                elif row.kind == CLIP_L and abs(row.pos - en) <= 1000 and (own or (not complete and jl is not None and row.pos == jl)):
                    side = 1
                else:
                    continue
                prev = tails[i][side].get(row.read_id)
                if prev is None or len(row.clip_seq) > len(prev):
                    tails[i][side][row.read_id] = (conf_clip(row.clip_seq, getattr(row, "clip_conf", None))
                                                   if with_mask else row.clip_seq)
    fa = open(a.fasta, "w") if a.fasta else None
    recruited_rows = []      # (read, site, allele, side, round, identity, match_len, full_tip, chosen)

    def _collect(rec: dict, site: str, allele: str = ""):
        for rid, v in rec.items():
            recruited_rows.append((rid, site, allele, v["side"], v["round"], v["identity"], v["match_len"], v["full_tip"], v["chosen"]))
    cand["status"] = cand.get("status", "")
    ref = None
    if a.ref:
        from .pair import RefIndex
        ref = RefIndex(a.ref)
    # M55: the duplicated core O = ref[jl..jr] of a pair row whose L junction lies before its R junction
    tsd_core = {i: ((ref.idx.seq(sites[i][0], v[1] - 1, v[0]) or "").upper() if v is not None and ref is not None else "")
                for i, v in tsd_core.items()}
    from .extend import recruit_matching

    def _seed(i, side: str) -> str:
        """The consensus tail big-events wrote for this row's allele of `side`, else the row's longest own tail."""
        c, st, en = sites[i]
        names, _ = site_reads[i]
        return _seed_of(partial.get((c, st, en, side), []), names, tails[i][0 if side == "R" else 1], with_mask, side)
    seeds = {i: (_seed(i, "R"), _seed(i, "L")) for i in sites}
    if getattr(a, "low_mem", False) and not a.legacy_pool:
        # low-mem pool: one streaming pass over pool.fa with ALL seed material as the target, so the walks start
        # from a warm candidate subpool; anything they still miss (a tail-overlap read of a later round) triggers the
        # pool's stall refill on demand. The breakpoint flanks join the target so carrier_depth's junction queries
        # (2 kb flank + 2 kb seed) see the spanning reads too - without them the brake's carrier depth would undercount.
        seed_seqs = [s for pair in seeds.values() for s in pair if s]
        seed_seqs += [t for r_t, l_t in tails.values() for t in (*r_t.values(), *l_t.values())]
        seed_seqs += [by_id[str(r.alt_seq)] for _, r in exact.iterrows() if str(r.alt_seq) in by_id]
        if a.ref:
            with pysam.FastaFile(a.ref) as rfa:
                have = set(rfa.references)
                for c, st, en in sites.values():
                    if c in have:
                        L = rfa.get_reference_length(c)
                        seed_seqs.append(rfa.fetch(c, max(0, st - 2500), min(L, st + 2500)))
                        if en > st:
                            seed_seqs.append(rfa.fetch(c, max(0, en - 2500), min(L, en + 2500)))
        n_new = pool.prime(seed_seqs)
        print(f"pool: low-mem prime with {len(seed_seqs)} seed sequence(s) collected {n_new} candidate read(s)",
              file=sys.stderr)

    # what a walk worker already asked of the pool for its walk's closure (`_pre_closure`): the polish of row i's
    # joined sequence, and the reads matching the closed sequence. Each is taken once, by the call it was made for.
    pre_polish, pre_match = {}, {}

    def _collect_matching(seq: str, site: str, tag: str, exclude=None):
        """Save the pool reads matching a known sequence (a one-sided tail or a resolved insert) for this site."""
        ids = pre_match.pop((seq, frozenset(exclude or ())), None)
        if ids is None:
            ids = list(recruit_matching(pool, seq, exclude=exclude))
        for rid in ids:
            recruited_rows.append((rid, site, "", tag, 0, "", len(seq), 0, 0))

    # exact / bridged insertions and replacements: recruit by the exported sequence; tandem duplications: by the unit
    for i, r in exact.iterrows():
        c, st, en = r.contig, int(r.start), int(r.end)
        if r["type"] == "DUP":
            if ref is not None:
                _collect_matching(ref.idx.seq(c, st - 1, en) or "", f"{c}:{st}-{en}", "unit")
        elif str(r.alt_seq) in by_id:
            _collect_matching(by_id[str(r.alt_seq)], f"{c}:{st}-{en}", "insert")
    os_sites = {i: v for i, v in sites.items() if i in one_sided.index}      # walked after the pairs (part A below)
    sites = {i: v for i, v in sites.items() if i in todo.index}
    # partner check before extension (shuai, 2026-09-17): a partner classified as another organism's homolog means
    # the reads leaving this breakpoint belong to another species - no recruitment, no walk; the tails are reported
    # as PARTIAL records and the site stays a lower bound
    skipped = 0
    for i in list(sites):
        pc = cand.at[i, "partner_class"] if "partner_class" in cand.columns else None
        if isinstance(pc, str) and pc == "homolog" and not a.extend_homolog:
            c, st, en = sites.pop(i)
            r_tails, l_tails = tails[i]
            cand.at[i, "status"] = (f"extension skipped: partner {cand.at[i, 'partners']} is another organism's homolog "
                                    f"(identity {cand.at[i, 'partner_identity']}, flank {cand.at[i, 'partner_flank_identity']}, "
                                    f"coverage {cand.at[i, 'partner_coverage']})")
            if fa is not None:
                write_partial(fa, cand, i, r_tails, l_tails)
            for tl in (r_tails, l_tails):
                if tl:
                    _collect_matching(max(tl.values(), key=len), f"{c}:{st}-{en}", "tail")
            skipped += 1
    if skipped:
        print(f"partner check: {skipped} site(s) not extended (partner is another organism's homolog)", file=sys.stderr)
    added_rows = []
    from .extend import polish_assembled

    def _low_freq(res) -> bool:
        """Round 28, item 2: does this walk's site get the own-read consensus (frequency estimate below --consensus-af)?"""
        f_ = getattr(res, "freq_est", None)
        return bool(a.consensus_af) and f_ is not None and f_ < a.consensus_af

    def _flanks(i):
        """The host the walk's haplotype sits between: 2 kb before the departure and from the base the L reads
        re-enter (a REP_PAIR: around the replaced interval; an att core: after the first O, since the allele carries
        the second, M55)."""
        c, st, en = sites[i]
        if str(cand.at[i, "type"]) == "REP_PAIR":
            return (ref.idx.seq(c, max(0, st - 1 - FLANK), st - 1) or "", ref.idx.seq(c, en, en + FLANK) or "", st - 1, en + 1)
        fr0 = st if tsd_core[i] else l_ref[i]
        return (ref.idx.seq(c, max(0, st - FLANK), st) or "", ref.idx.seq(c, fr0, fr0 + FLANK) or "", st, fr0 + 1)

    def _done_seq(res):
        """The sequence a pair walk closed with (the walks' overlap, or a re-entry at both partner breakpoints)."""
        return res.bridged.seq if res.bridged else (res.reentry_seq if res.status == "reentry_both" else None)

    def _polish(i, seq: str, res) -> tuple:
        """The polish (M14) of row i's closed sequence between its host flanks: (sequence, note, crossing reads,
        the polish's read counts).
        M147: an overlap closure's evidence is the reads crossing the walks' meeting window (the bridge's overlap in
        the joined sequence), counted by the polish from the reads it places; a re-entry closure has no meeting
        window (its walks landed at the partner breakpoints).
        Round 28, item 2: every read holding the haplotype votes the ALT and counts for the meeting; at a
        low-frequency site a read with a strictly better placement elsewhere in --ref (a relative's version of the
        insert, which could out-vote the few carriers) is another genome's and does not vote."""
        fl, fr, _, _ = _flanks(i)
        br_ = getattr(res, "bridged", None)
        meet = (br_.r_start, br_.r_start + br_.overlap) if br_ is not None else None
        xc = {}
        seq, pol_note, crossing = polish_assembled(seq, pool, fl, fr, min_identity=a.min_identity, meet=meet, counts=xc,
                                                  ref=ref if _low_freq(res) else None)
        return seq, pol_note, crossing, xc

    def _pre_closure(i, res):
        """In a walk worker, after row i's pair walk: what `_closure` and the `_collect_matching` after it will ask
        of the pool, asked here (the polish and the matching reads were a third of extend on a set whose walks all
        close, stress_prophage s3: 127 of 410 s, serial in the parent). None for a walk that did not close; else
        (sequence handed to the polish, the polish or None without --ref, the closed sequence, matching read ids)."""
        seq = _done_seq(res)
        if seq is None:
            return None
        if str(cand.at[i, "type"]) == "INS_PAIR":
            seq = seq + tsd_core[i]
        pol = _polish(i, seq, res) if ref is not None else None
        closed = pol[0] if pol else seq
        return seq, pol, closed, list(recruit_matching(pool, closed, exclude=set(res.recruited)))

    def _closure(i, seq: str, how: str, res):
        """A closed walk: polished (M14), described against the reference once, its rows replacing the pair row."""
        c, st, en = sites[i]
        t_ = str(cand.at[i, "type"])
        if t_ == "INS_PAIR":
            seq = seq + tsd_core[i]                    # M55: the duplicated core belongs to the inserted haplotype
        rows = []
        crossing, xc = None, {}
        if ref is not None:
            fl, fr, er, el = _flanks(i)
            low_ = _low_freq(res)
            seq, pol_note, crossing, xc = pre_polish.pop((i, seq), None) or _polish(i, seq, res)
            if low_:
                how = f"{how}; own-read consensus (freq {res.freq_est:.2f})"
            if pol_note:
                how = f"{how}; {pol_note}"
            if getattr(res, "brake_note", ""):
                how = f"{how}; {res.brake_note}"       # round 28: a meeting through a brake-stopped tip, proven by reads
                if crossing is None:
                    crossing = res.closure_reads
            path = describe(fl + seq + fr, c, ref, hint_lo=er, hint_hi=el, expect_r=er, expect_l=el)
            evs = events_from_path(path, lambda c_, x, y: ref._seq(c_, max(x, 0), y) or "") if path.anchoring == "two_sided" else []
            if evs:
                reads = [x for x in str(cand.at[i, "reads"]).split(",") if x]
                ident = tuple(cand.at[i, k] if k in cand.columns else None for k in ("id_median", "id_min", "id_max"))
                rows = rows_from_path(path, evs, reads, int(cand.at[i, "support_l"]), int(cand.at[i, "support_r"]),
                                      ident=ident, edge=int(cand.at[i, "edge"]), by="extension", fa=fa,
                                      walk_id=f"{c}:{path.jr}-{path.jl}:extension", max_read_names=MAX_READ_NAMES)
            else:
                how = f"{how}; the closed haplotype describes no event against the reference ({path.to_string()})"
        status = f"bridged after {res.rounds} rounds ({how}, seeds {len(res.seed_r)}+{len(res.seed_l)})"
        if _cut_tips_note(res):
            status += f"; {_cut_tips_note(res)}"       # ont: a private tip of the walk was dropped (extend._private_tip)
        xs = (_xs(res, *((xc.get("own"), xc.get("foreign")) if getattr(res, "bridged", None) is not None else (None, None)),
                  polish_foreign=xc.get("foreign_reads", ())) if xs_on else "")
        if rows:
            base = {col: cand.at[i, col] for col in cand.columns}
            for k, r in enumerate(rows):
                row = dict(base) if k else None
                for col in _DESCRIBED:
                    if col in r:
                        if k:
                            row[col] = r[col]
                        else:
                            cand.at[i, col] = r[col]
                note = f"{status}; {r['status']}"
                if k:
                    row["status"] = note
                    row["closure_reads"] = crossing
                    if xs_on:
                        row["cross_sample"] = xs
                    added_rows.append(row)
                else:
                    cand.at[i, "status"] = note
                    cand.at[i, "closure_reads"] = crossing
                    if xs_on:
                        cand.at[i, "cross_sample"] = xs
            return seq
        # no reference to describe against (unit runs), or nothing the reference would call an event: the walk's
        # sequence as written
        cand.at[i, "alt_seq"] = _seq_id(seq)
        cand.at[i, "closure_reads"] = crossing
        if xs_on:
            cand.at[i, "cross_sample"] = xs
        cand.at[i, "closed_by"] = "extension"          # the two walks met (graph.closure_evidence, R1)
        if t_ == "REP_PAIR":
            cand.at[i, "type"] = "REP"; cand.at[i, "ins_size"] = len(seq)
        else:
            cand.at[i, "type"] = "INS"; cand.at[i, "size"] = len(seq); cand.at[i, "ins_size"] = len(seq)
        cand.at[i, "status"] = status
        if fa:
            fa.write(f">{c}:{st}-{en} {cand.at[i, 'type']} ins_size={len(seq)} by=extension\n{seq}\n")
        return seq

    def _one_sided(base: dict, side: str, at: int, names: list, tail: str, far, note: str) -> dict:
        """One breakpoint of a nominated pair no walk joined: its own reads, its walked tail, its far anchor."""
        row = dict(base)
        row.update(type=f"CLIP_{side}_ONLY", start=at, end=at, size=len(tail), ins_size=len(tail), support=len(names),
                   support_l=len(names) if side == "R" else 0, support_r=len(names) if side == "L" else 0,
                   reads=",".join(names[:MAX_READ_NAMES]), paired_by="", shared_free="", junction_r=at if side == "R" else None,
                   junction_l=at if side == "L" else None, alt_seq="", anchoring=f"one_sided_{side}",
                   far_anchor="" if far is None else f"{far[0]}:{far[1]}-{far[2]}:{far[3]}", status=note, closed_by="")
        if fa is not None and tail:
            fa.write(f">{base['contig']}:{at}-{at} CLIP_{side}_ONLY PARTIAL side={side} allele=1/1 reads={len(names)} "
                     f"len={len(tail)} read={names[0] if names else ''} by=walk\n{tail}\n")
        return row

    def _walk_one_sided() -> dict:
        """Part A (shuai, 2026-10-09): every one-sided row is walked from its own consensus tail (trimmed where it
        re-enters the reference, as a pair's seeds are) by `extend_insertion(..., one_sided=side)`: the pair walk's
        guards, no partner. Positions follow the pair rows' convention: the R side at its last aligned base, the L
        side at the base before its first aligned base (`l_ref`). A row whose partner contig is another organism's
        homolog is not walked (the pairs' gate); its tail recruits as before. Returns {row: (walk, side, junction,
        own reads, seed length)} for the pairing pass; the rows are rewritten after it (`_pair_walked_sides`)."""
        out = {}
        for i, (c, st, en) in os_sites.items():
            inp = os_in[i] if i in os_in else _os_inputs(i)
            if inp is None:
                seed = seeds[i][0 if str(cand.at[i, "type"]) == "CLIP_R_ONLY" else 1]
                cand.at[i, "status"] = (f"{cand.at[i, 'status']}; one-sided walk skipped: partner {cand.at[i, 'partners']} "
                                        f"is another organism's homolog")
                if len(seed) >= 200:
                    _collect_matching(seed, f"{c}:{st}-{en}", "tail")
                continue
            side, j, p_, seed, own_t = inp
            if len(seed) < 200:
                cand.at[i, "status"] = (f"{cand.at[i, 'status']}; one-sided walk: seed {len(seed)} bp after trimming, "
                                        f"shorter than the 200 bp a walk starts from")
                continue
            t1 = time.time()
            res = prewalk_os[i] if i in prewalk_os else _walk_os(i, side, p_, seed, own_t)
            t1 -= walk_secs.get(("os", i), 0.0)
            _collect(res.recruited, f"{c}:{st}-{en}", str(cand.at[i, "allele"]) if isinstance(cand.at[i, "allele"], str) else "")
            names = [x for x in str(cand.at[i, "reads"]).split(",") if x and x != "nan"]
            out[i] = (res, side, j, names, len(seed))
            if getattr(res, "freq_est", None) is not None:
                cand.at[i, "freq_est"] = round(res.freq_est, 3)
            print(f"  walk one-sided {c}:{j} {side}: {res.status} after {res.rounds} rounds, seed {len(seed)} -> "
                  f"{res.lower_bound} bp, {len(res.used)} reads used, carrier depth {res.carrier_depth.get(side)}, "
                  f"{time.time()-t1:.1f}s", file=sys.stderr)
        return out

    def _pair_walked_sides(os_walked: dict) -> tuple:
        """Part B (shuai, 2026-10-09): the walked one-sided breakpoints of a contig are paired by their walks. Sides:
        the one-sided rows just walked, the split-back sides of nominated pairs (`split`), the open sides of unclosed
        pair rows; a side whose walk landed at its own pair's partner breakpoint is that pair's (round 14) and is not
        offered. Candidates: `extend.pairing_candidates` (the 5 nearest compatible walks of the other side plus the walk
        a walk-off names), never a row's own two sides, never two pair rows of one site (the alleles of one site are
        the re-pairing block's below, and a pair made by tail evidence is not re-paired, D7). Judgement: the walks'
        closure rule (`rejoin_walks` with the two junctions' host flanks); assignment: `assign_walk_pairs` (mutual
        best, unique partner). A closure rewrites the R side's row as the pair (A, B) and closes it (`_closure`); the
        L side's row is dropped, or, a pair row, keeps its other side as a one-sided breakpoint. Every unpaired
        one-sided row keeps its walked tail. Returns (rows to drop, one-sided sides to add beside a closure)."""
        from .extend import WalkSide, side_view, pairing_candidates, assign_walk_pairs, rejoin_walks, self_reentry, shared_material
        from .haplotype import CLIP_TOL, MOLECULE_FLANK, reads_on_molecule
        from .signals import REP_MIN as _REP_MIN
        info = {}        # key (row, side) -> (kind, row, side, pos, names, walk, far, tail)
        for i, (res, side, j, names, _) in os_walked.items():
            info[(i, side)] = ("one", i, side, j, names, res, res.far_anchor.get(side), res.seed_r if side == "R" else res.seed_l)
        split_rows = {e[0] for e in split}
        for i, base, note, sides_ in split:
            res = walked.get(i, (None,))[0]
            if res is None or res.landed:
                continue        # a landing is its own pair's evidence (round 14): the row is not offered
            for side, at, names, tail, far in sides_:
                if tail:
                    info[(i, side)] = ("split", i, side, at, names, side_view(res, side), far, tail)
        for i, (res, nr, nl, closed_) in walked.items():
            if closed_ or i in split_rows or res.landed:
                continue
            c_, st_, en_ = sites[i]; t_ = str(cand.at[i, "type"])
            jr_, jl_ = site_junc[i]
            r_at = jr_ if jr_ is not None else (st_ if t_ == "INS_PAIR" else st_ - 1)
            l_at = jl_ if jl_ is not None else (st_ + 1 if t_ == "INS_PAIR" else en_ + 1)
            for side, at, names, tail in (("R", r_at, nr, res.seed_r), ("L", l_at, nl, res.seed_l)):
                if tail:
                    info[(i, side)] = ("pair", i, side, at, names, side_view(res, side), res.far_anchor.get(side), tail)
        contig_of = {k: cand.at[k[0], "contig"] for k in info}
        ws = [WalkSide(k, str(contig_of[k]), v[2], v[3], v[5]) for k, v in info.items()]

        def same_site(i, j):
            return (str(cand.at[i, "type"]) == str(cand.at[j, "type"]) and abs(sites[i][1] - sites[j][1]) <= _REP_MIN
                    and abs(l_ref[i] - l_ref[j]) <= _REP_MIN)

        def exclude(rk, lk):
            i, j = rk[0], lk[0]
            return i == j or (info[rk][0] != "one" and info[lk][0] != "one" and same_site(i, j))
        cands_ = pairing_candidates(ws, clip_tol=CLIP_TOL, exclude=exclude)
        accepted_seqs = []      # (row, closed sequence) of this pass's closures: a site's material too

        def site_materials(c, positions, skip):
            """M157: the material of every OTHER allele / walk at a site: rows of contig c with a junction within
            CLIP_TOL of `positions`, minus the rows in `skip`; their exported sequences (big-events' alleles, by
            alt_seq), their consensus PARTIAL tails, their walks (one-sided and pair), and this pass's closures."""
            out = []

            def near(k):
                ps = []
                for col in ("start", "end", "junction_r", "junction_l"):
                    if col in cand.columns:
                        v = pd.to_numeric(cand.at[k, col], errors="coerce")
                        if pd.notna(v):
                            ps.append(int(v))
                return any(abs(p - q) <= CLIP_TOL for p in positions for q in ps)
            for k in cand.index:
                if k in skip or str(cand.at[k, "contig"]) != c or not near(k):
                    continue
                v = by_id.get(str(cand.at[k, "alt_seq"]))
                if v:
                    out.append(((k, f"{cand.at[k, 'type']} {cand.at[k, 'start']}"), v))
                st_k, en_k = int(cand.at[k, "start"]), int(cand.at[k, "end"])
                for sd in ("R", "L"):
                    for _, t in partial.get((c, st_k, en_k, sd), []):
                        out.append(((k, f"{cand.at[k, 'type']} {st_k} {sd} tail"), t))
                if k in os_walked:
                    r_ = os_walked[k][0]
                    out.append(((k, f"{cand.at[k, 'type']} {st_k} walk"), r_.seed_r or r_.seed_l))
                if k in walked:
                    r_ = walked[k][0]
                    out += [((k, f"{cand.at[k, 'type']} {st_k} {sd} walk"), t) for sd, t in (("R", r_.seed_r), ("L", r_.seed_l)) if t]
                    if r_.bridged is not None:
                        out.append(((k, f"{cand.at[k, 'type']} {st_k} allele"), r_.bridged.seq))
            out += [((k, f"closure at row {k}"), q) for k, q in accepted_seqs if k not in skip]
            return out
        def walk_molecule(c, left_end, seq, right_start):
            """M217: the molecule a walk proposes, host ..left_end (1-based, MOLECULE_FLANK bases) + seq + host
            right_start.. (MOLECULE_FLANK bases); '' without a reference (nothing to test against)."""
            if ref is None or not seq:
                return ""
            fl = ref.idx.seq(c, max(0, left_end - MOLECULE_FLANK), left_end) or ""
            fr = ref.idx.seq(c, right_start - 1, right_start - 1 + MOLECULE_FLANK) or ""
            return fl + seq + fr

        def pool_reads(names):
            """The sequences of the named reads the pool holds ({} for a read it does not)."""
            out = {}
            for n in names:
                try:
                    s = pool.get(n) if isinstance(pool, dict) else pool.get([n]).get(n)
                except (KeyError, ValueError, AttributeError, TypeError):
                    s = None
                if s:
                    out[n] = s
            return out

        def row_on_molecule(k, materials, molecule):
            """M217: True when row k has no read of its own beside `molecule`: at least one of its reads holding its
            material was tested and every such read lies on the molecule end to end (`haplotype.reads_on_molecule`).
            Reads the pool does not hold leave the row as it is."""
            names = [x for x in str(cand.at[k, "reads"]).split(",") if x and x != "nan"]
            fit, tested = reads_on_molecule(pool_reads(names), molecule, materials)
            return bool(tested) and set(fit) == tested

        def foreign_allele(seq, own_parts, c, positions, skip, molecule=""):
            """M157: the first material of ANOTHER molecule of the site that `seq` runs through, or None. A row whose
            material `seq` shares (>= 300 bp at the identity bar) is that molecule's, unless every part this walk's own
            reads carry (`own_parts`) is that row's material too: then the walk is a view of the same allele (one
            insertion seen from its own clip rows, grid long_af1.0_d30_s1 741326: a duplicate the graph folds), not a
            switch into another allele's reads (2678_C 227230: its own 2,158 bp are in no material of REP_22).
            M217 (2026-12-05): nor is a row whose reads all lie on the walk's own `molecule` end to end (host flank +
            walk + host flank, `walk_molecule`) another molecule: it has no read of its own, its junctions are junctions
            INSIDE the walk's molecule (kpn ERR10854400_1_C 3305189: the 63.5 kb insertion holds a 1 kb copy of host
            3114552-3115537 5,902 bp before its end, and the reads from its end make a REP 3115538-3305189 of those
            5,902 bp; the R walk crossed the whole insertion and was cut at that REP's material). A real other allele has
            reads crossing its own far junction from host the walk's molecule does not hold."""
            mats = site_materials(c, positions, skip)
            hits = shared_material(seq, mats, min_len=300, min_identity=a.min_identity)
            for (k, lab), s_st, s_en in sorted(hits, key=lambda x: x[1]):
                mk = [m for m in mats if m[0][0] == k]
                if all(shared_material(op, mk, min_len=min(300, len(op)), min_identity=a.min_identity)
                       for op in own_parts if op):
                    continue
                if molecule and row_on_molecule(k, [m for _, m in mk], molecule):
                    continue
                return lab, [h for h in hits if h[0][0] == k]
            return None
        tries, reasons, n_tried = [], {}, {}
        for rk, lk in sorted(cands_, key=lambda t: (str(t[0]), str(t[1]))):
            A, B = info[rk][3], info[lk][3]
            c = str(contig_of[rk])
            why = []
            rj = rejoin_walks(info[rk][5], info[lk][5], pool, ref=ref, contig=c, min_identity=a.min_identity, closure_min=a.closure_reads,
                              junctions=(A, B), why=why)
            for k in (rk, lk):
                n_tried[k] = n_tried.get(k, 0) + 1
            if rj is not None and rj.bridged is not None:
                # M157: an overlap lying in another same-site allele's material is no evidence of one molecule (M145's
                # rule at the site, where the material is novel to --ref)
                tr_, tl_ = info[rk][7] or "", info[lk][7] or ""
                sh = foreign_allele(rj.bridged.overlap_seq, (tr_[:1000], tl_[-1000:]), c, (A, B), {rk[0], lk[0]},
                                    molecule=walk_molecule(c, A, rj.bridged.seq, B))
                if sh:
                    why.append(f"the walks overlap inside the material of {sh[0]} at this site (M157 / M145)")
                    rj = None
            if rj is None:
                for k, other in ((rk, f"L walk at {B}"), (lk, f"R walk at {A}")):
                    reasons.setdefault(k, []).append(f"{other}: {why[-1] if why else 'no closure'}")
                continue
            tries.append((rk, lk, rj))
        accepted, flagged = assign_walk_pairs(tries, min_identity=a.min_identity)
        taken = {k for r, l, _ in accepted for k in (r, l)}
        notes = {}
        for k, n in flagged.items():
            other = "L" if k[1] == "R" else "R"
            notes[k] = (f"its {k[1]} walk overlaps {n} {other} walks within the error budget: a multi-copy element, "
                        f"flagged, not paired")
        for k, v in info.items():
            if k in taken or k in notes:
                continue
            if k in reasons:
                rs = reasons[k]
                notes[k] = f"pairing: {n_tried.get(k, 0)} candidate walk(s), none joins it (" + "; ".join(rs[:5]) + (
                    f"; {len(rs) - 5} more" if len(rs) > 5 else "") + ")"
            elif n_tried.get(k, 0):
                notes[k] = f"pairing: {n_tried[k]} candidate walk(s) close with it but another walk is their partner"
        drop_, side_only_ = [], []
        base_of = {i: {col: cand.at[i, col] for col in cand.columns} for i in {k[0] for k in info}}
        hosts = {r[0] for r, _, _ in accepted}

        def as_pair(i, c, A, B, nr, nl, paired_by):
            """Row i becomes the pair (A, B) - an INS_PAIR at A when fewer than REP_MIN reference bases lie between the
            junctions (a target-site duplication when B <= A, M55), else the REP_PAIR of A+1..B-1 - with reads nr + nl,
            ready for `_closure`. Returns (start, end)."""
            is_ins = (B - 1 - A) < _REP_MIN
            t_ = "INS_PAIR" if is_ins else "REP_PAIR"
            st, en = (A, A) if is_ins else (A + 1, B - 1)
            sites[i] = (c, st, en)
            cand.at[i, "type"] = t_; cand.at[i, "start"] = st; cand.at[i, "end"] = en
            if "junction_r" in cand.columns:
                cand.at[i, "junction_r"] = A
            if "junction_l" in cand.columns:
                cand.at[i, "junction_l"] = B
            cand.at[i, "paired_by"] = paired_by; cand.at[i, "shared_free"] = ""
            l_ref[i] = B - 1
            site_junc[i] = (A, B)
            tsd_core[i] = ((ref.idx.seq(c, B - 1, A) or "").upper() if is_ins and ref is not None and B <= A else "")
            names = list(dict.fromkeys(nr + nl))
            cand.at[i, "reads"] = ",".join(names[:MAX_READ_NAMES])
            cand.at[i, "support"] = len(names)
            cand.at[i, "support_l"], cand.at[i, "support_r"] = len(nr), len(nl)
            return st, en

        for rk, lk, rj in accepted:
            i, j = rk[0], lk[0]
            kind_r, _, _, A, nr, _, _, _ = info[rk]
            kind_l, _, _, B, nl, _, _, _ = info[lk]
            c = str(contig_of[rk])
            st, en = as_pair(i, c, A, B, nr, nl, "walks")
            how = (f"overlap {rj.bridged.overlap} dangle={rj.bridged.dangle_r},{rj.bridged.dangle_l}" if rj.bridged
                   else f"reference re-entry at both partner breakpoints, {rj.reentry_note}")
            how = (f"paired by walks: the R walk of the {kind_r} breakpoint at {A} and the L walk of the {kind_l} "
                   f"breakpoint at {B}; {how}")
            closed = _closure(i, rj.bridged.seq if rj.bridged else rj.reentry_seq, how, rj)
            accepted_seqs.append((i, rj.bridged.seq if rj.bridged else rj.reentry_seq))
            _collect_matching(closed, f"{c}:{st}-{en}", "insert", exclude=set(rj.recruited))
            pm = _partner_match(c, st, closed)
            if pm is not None:
                cand.at[i, "partner_match"] = f"{pm[0]},{pm[1]}"
            if i in walked:
                walked[i] = (walked[i][0], nr, nl, True)
            print(f"{c}:{st}-{en}: {cand.at[i, 'status']}", file=sys.stderr)
        # decision 2 (shuai, 2026-10-09): a one-sided walk no pair took that crossed the whole insertion and walked off
        # into the host at its OWN breakpoint (hostblock s1 1099803: the R walk crossed the 2,537 bp IS and entered the
        # host at 1099804) has re-entered at its partner breakpoint: the insertion's two junctions are its own junction
        # and the host base the walk-off names, the walked novel part is the allele. It is a candidate like any closure
        # (`_closure`: polished, described, rows by="extension", so closed_by = extension and the graph's R1 decides with
        # the sample's own reads crossing each junction), its tier round 5's reentry_self ("re-entry at its own
        # breakpoint"). A walk-off away from its own junction is unchanged (a far anchor, part B's partner naming).
        self_closed = set()
        for i, (res, side, j, names, seed_len) in os_walked.items():
            if (i, side) in taken:
                continue
            tail = res.seed_r if side == "R" else res.seed_l
            c = str(cand.at[i, "contig"])
            why = []
            ab = self_reentry(res, side, j, c, pool, ref=ref, min_identity=a.min_identity, why=why)
            if ab is None:
                if why:
                    notes[(i, side)] = notes[(i, side)] + "; " + why[0] if (i, side) in notes else why[0]
                continue
            A, B = ab
            at = res.reentry_at[side]
            own_j = j + 1 if side == "R" else j - 1
            # M157: the walk beyond what the row's own reads carry (its seed) runs through the material of another
            # allele of this site: the reads that carried it from there are that allele's, and its re-entry is theirs
            # (real panel 2678_C 227230: 2,158 bp of its own material, then a 4,055 bp body identical to REP_22's insert,
            # carried by REP_22's reads to the host 2 bp past the junction). No closure; the row keeps the walk up to
            # where the shared material begins, the refusal named.
            beyond = tail[seed_len:] if side == "R" else tail[:max(len(tail) - seed_len, 0)]
            own_part = tail[:seed_len] if side == "R" else tail[max(len(tail) - seed_len, 0):]
            # M217: a row whose reads all lie on this walk's molecule is a junction inside it, not another allele
            mol_ = walk_molecule(c, j, tail, at[1]) if side == "R" else walk_molecule(c, at[1], tail, j)
            fa_ = foreign_allele(beyond, (own_part,), c, (j, at[1]), {i}, molecule=mol_)
            if fa_:
                lab, sh = fa_
                if side == "R":
                    cut = seed_len + min(x[1] for x in sh)
                    res.seed_r = res.seed_r[:cut]
                else:
                    cut = max(len(tail) - seed_len, 0) - max(x[2] for x in sh)
                    res.seed_l = res.seed_l[len(res.seed_l) - (seed_len + cut):]
                res.far_anchor.pop(side, None); res.reentry_at.pop(side, None)
                kept = len(res.seed_r if side == "R" else res.seed_l)
                note = (f"the walk runs through the material of another allele at this site ({lab}) after "
                        f"{kept} bp: its re-entry at {at[1]} is that allele's, unproven (M157 / M145)")
                notes[(i, side)] = notes[(i, side)] + "; " + note if (i, side) in notes else note
                continue
            st, en = as_pair(i, c, A, B, names if side == "R" else [], names if side == "L" else [], "self_reentry")
            if str(cand.at[i, "type"]) == "REP_PAIR":   # the landing lies past the slack on the host side (M180 second form)
                how = (f"closed by re-entry on its own side: the {side} walk carries {len(tail)} bp of novel sequence "
                       f"({res.rounds} rounds) and walks off into the host at {at[1]}, {at[1] - own_j:+d} bp from the base "
                       f"after its junction {j}: the material replaces {st}-{en}; no walk of the other side")
            else:
                how = (f"closed by re-entry at its own breakpoint: the {side} walk crosses the insertion ({len(tail)} bp of "
                       f"novel sequence in {res.rounds} rounds) and walks off into the host at {at[1]}, "
                       f"{at[1] - own_j:+d} bp from the base after its junction {j}; no walk of the other side")
            closed = _closure(i, tail, how, res)
            _collect_matching(closed, f"{c}:{st}-{en}", "insert", exclude=set(res.recruited))
            pm = _partner_match(c, st, closed)
            if pm is not None:
                cand.at[i, "partner_match"] = f"{pm[0]},{pm[1]}"
            if xs_on and not str(cand.at[i, "cross_sample"]):
                cand.at[i, "cross_sample"] = _xs(res)
            self_closed.add((i, side))
            print(f"{c}:{st}-{en}: {cand.at[i, 'status']}", file=sys.stderr)
        # what each touched row becomes
        for k in sorted(taken, key=str):
            i, side = k
            kind = info[k][0]
            if kind == "one":
                if side == "L" and i not in hosts:
                    drop_.append(i)
                continue
            if i in walked:
                walked[i] = (walked[i][0], walked[i][1], walked[i][2], True)     # no re-pairing, no PARTIAL record
        new_split = []
        for i, base, note, sides_ in split:
            if i in hosts:
                rest = [sd for sd in sides_ if sd[0] == "L" and (i, "L") not in taken]
                if rest:
                    side_only_.append((base, f"{note}; its R walk closes with another breakpoint's L walk: the L side is "
                                             f"reported as a one-sided breakpoint", rest))
                continue
            kept = [sd for sd in sides_ if (i, sd[0]) not in taken]
            new_split.append((i, base, note + "".join(f"; {sd[0]} side: {notes[(i, sd[0])]}" for sd in kept if (i, sd[0]) in notes),
                              kept))
        split[:] = new_split
        for i in {k[0] for k, v in info.items() if v[0] == "pair"}:
            r_t, l_t = (i, "R") in taken, (i, "L") in taken
            res, nr, nl, _ = walked[i]
            if i in hosts:
                if (i, "L") in info and not l_t:
                    _, _, _, l_at, _, _, far_l, tail_l = info[(i, "L")]
                    side_only_.append((base_of[i], f"{base_of[i]['status']}; its R walk closes with another breakpoint's "
                                                   f"L walk: the L side is reported as a one-sided breakpoint",
                                       [("L", l_at, nl, tail_l, far_l)]))
            elif l_t:
                kept = []
                if (i, "R") in info:
                    _, _, _, r_at, _, _, far_r, tail_r = info[(i, "R")]
                    kept = [("R", r_at, nr, tail_r, far_r)]
                split.append((i, base_of[i], f"{base_of[i]['status']}; its L walk closes with another breakpoint's R walk: "
                                             f"the R side is reported as a one-sided breakpoint", kept))
            else:
                for side in ("R", "L"):
                    if (i, side) in notes:
                        cand.at[i, "status"] = f"{cand.at[i, 'status']}; {side} side: {notes[(i, side)]}"
        # every one-sided row no closure took keeps its walked tail
        for i, (res, side, j, names, seed_len) in os_walked.items():
            if (i, side) in taken or (i, side) in self_closed:
                continue
            tail = res.seed_r if side == "R" else res.seed_l
            far = res.far_anchor.get(side)
            note = (f"one-sided walk: {res.status} after {res.rounds} rounds (seed {seed_len} -> {len(tail)} bp)"
                    + (f"; own-read consensus (freq {res.freq_est:.2f})" if _low_freq(res) else "")
                    + (f"; far anchor {far[0]}:{far[1]}-{far[2]}:{far[3]}" if far else "")
                    + (f"; {res.contested[side]}" if side in res.contested else "")
                    + "".join(f"; {n_}" for s_, _, n_ in res.refused if s_ == side)
                    + "".join(f"; {n_}" for n_ in [_cut_tips_note(res, side)] if n_))
            if (i, side) in notes:
                note += f"; {notes[(i, side)]}"
            cand.at[i, "status"] = f"{cand.at[i, 'status']}; {note}"
            if xs_on:
                cand.at[i, "cross_sample"] = _xs(res)
            if far and not str(cand.at[i, "far_anchor"]):
                cand.at[i, "far_anchor"] = f"{far[0]}:{far[1]}-{far[2]}:{far[3]}"
            if len(tail) <= seed_len:
                # the walk added nothing: the row keeps big-events' tail. A walk-off can cut the walk INTO its seed
                # (to 0 bp when the consensus tail is itself host sequence from elsewhere, an adjacency: stress_hostblock
                # s1 398962 / 551992); that tail is the breakend's evidence, and an emptied tail is M13's dissolved row
                continue
            cand.at[i, "size"] = len(tail); cand.at[i, "ins_size"] = len(tail)
            if far:
                cand.at[i, "far_anchor"] = f"{far[0]}:{far[1]}-{far[2]}:{far[3]}"
            if fa is not None and tail:
                fa.write(f">{cand.at[i, 'contig']}:{j}-{j} CLIP_{side}_ONLY PARTIAL side={side} allele=1/1 reads={len(names)} "
                         f"len={len(tail)} read={names[0] if names else ''} by=walk\n{tail}\n")
        if accepted or flagged or self_closed:
            print(f"pairing of walked breakpoints: {len(info)} side(s), {len(cands_)} candidate pair(s), {len(tries)} "
                  f"closure(s) possible, {len(accepted)} paired, {len(flagged)} flagged multi-copy, "
                  f"{len(self_closed)} one-sided walk(s) re-entering at their own breakpoint", file=sys.stderr)
        return drop_, side_only_

    def _pair_inputs(i):
        """A pair row's walk inputs: its own tails per side, the consensus seeds trimmed where they re-enter the
        reference, the seeds' lengths before trimming, and each side's read names."""
        c, st, en = sites[i]
        r_tails, l_tails = tails[i]
        seed_r, seed_l = seeds[i]
        raw_r, raw_l = len(seed_r), len(seed_l)
        # the side's reads before trimming drops a tail; a side without clip tails (reads carrying the event in one
        # alignment, CIGAR carriers) is the row's own reads (stress_circle s1 1059412: six CIGAR carriers of a REP_PAIR
        # split back with no read on either side, and the breakpoints vanished) less the OTHER side's clip reads, which
        # belong to that side (near s1 1050206: one read's R side borrowed the L clip of a read of another IS copy and
        # came back as a 2-read breakpoint)
        own_reads = [x for x in str(cand.at[i, "reads"]).split(",") if x] if isinstance(cand.at[i, "reads"], str) else []
        names_r = list(r_tails) or [x for x in own_reads if x not in l_tails]
        names_l = list(l_tails) or [x for x in own_reads if x not in r_tails]
        if ref is not None:
            # the R tail re-enters where the L reads do (an att core: |O| bp before st); the L tail's block hl O ends
            # at the R junction, i.e. at END - so the L trim keeps END (M55)
            r_at = min(st, l_ref[i] + 1)
            seed_r = ref.trim_tail(seed_r, "R", c, r_at) if seed_r else ""
            seed_l = ref.trim_tail(seed_l, "L", c, en) if seed_l else ""
            r_tails = {k: t for k, t in ((k, ref.trim_tail(v, "R", c, r_at)) for k, v in r_tails.items()) if len(t) >= 200}
            l_tails = {k: t for k, t in ((k, ref.trim_tail(v, "L", c, en)) for k, v in l_tails.items()) if len(t) >= 200}
        return r_tails, l_tails, seed_r, seed_l, raw_r, raw_l, names_r, names_l

    def _walk_pair(i, seed_r, seed_l, r_tails, l_tails):
        """The two walks of a pair row (`extend_insertion`); the site's own clipped reads always take part (their
        tails may reach further than the seed pair)."""
        c, st, en = sites[i]
        walk_reads = {f"tailR:{k}": v for k, v in r_tails.items()}; walk_reads.update({f"tailL:{k}": v for k, v in l_tails.items()})
        return extend_insertion(seed_r, seed_l, pool, min_identity=a.min_identity, max_rounds=a.max_rounds, max_len=a.max_len,
                                site_reads=walk_reads, tip_len=a.tip_len, max_hits=a.max_hits or None,
                                ref=ref, contig=c, a_pos=st, b_pos=en, l_junction=l_ref[i], core=tsd_core[i],
                                depth_ratio=a.depth_ratio, closure_min=a.closure_reads, consensus_af=a.consensus_af)

    def _os_inputs(i):
        """A one-sided row's walk inputs: None when its partner contig is another organism's homolog (not walked),
        else (side, junction, walk position, seed trimmed where it re-enters the reference, own tails trimmed).
        Positions follow the pair rows' convention: the R side at its last aligned base, the L side at the base
        before its first aligned base (`l_ref`)."""
        c, st, en = os_sites[i]
        side = "R" if str(cand.at[i, "type"]) == "CLIP_R_ONLY" else "L"
        jr_, jl_ = site_junc[i]
        j = jr_ if side == "R" else jl_
        seed = seeds[i][0 if side == "R" else 1]
        own_t = tails[i][0 if side == "R" else 1]
        pc = cand.at[i, "partner_class"] if "partner_class" in cand.columns else None
        if isinstance(pc, str) and pc == "homolog" and not a.extend_homolog:
            return None
        p_ = j if side == "R" else j - 1
        if ref is not None:
            seed = ref.trim_tail(seed, side, c, p_) if seed else ""
            own_t = {k: t for k, t in ((k, ref.trim_tail(v, side, c, p_)) for k, v in own_t.items()) if len(t) >= 200}
        return side, j, p_, seed, own_t

    def _walk_os(i, side, p_, seed, own_t):
        c, st, en = os_sites[i]
        walk_reads = {f"tail{side}:{k}": v for k, v in own_t.items()}
        return extend_insertion(seed if side == "R" else "", seed if side == "L" else "", pool, min_identity=a.min_identity,
                                max_rounds=a.max_rounds, max_len=a.max_len_one_sided, site_reads=walk_reads, tip_len=a.tip_len,
                                max_hits=a.max_hits or None, ref=ref, contig=c, a_pos=p_ if side == "R" else None,
                                b_pos=p_ if side == "L" else None, l_junction=p_ if side == "L" else None,
                                depth_ratio=a.depth_ratio, one_sided=side, consensus_af=a.consensus_af)

    fwd = os.path.join(workdir, "foreign") if xs_on else None       # the run's own foreign store (never the shared pool dir)
    if getattr(a, "foreign_hits", None):
        # pre-screened reads (bench/screen_sources.sh foreign_hits/<sample>.fa): reads whose header names groups= are
        # kept for this run's contigs only (a batch screen covers every contig of a sample); a file without groups=
        # (an older screen, e.g. one host's own) is loaded whole
        import glob as _glob
        groups_ = sorted({v[0] for v in sites.values()} | {v[0] for v in os_sites.values()})
        for fa_ in sorted(_glob.glob(os.path.join(a.foreign_hits, "*.fa")) + _glob.glob(os.path.join(a.foreign_hits, "*.fasta"))):
            smp = re.sub(r"\.(fa|fasta)$", "", os.path.basename(fa_))
            if smp == pool.sample:
                print(f"foreign hits: {fa_} is this run's own sample {smp}: skipped", file=sys.stderr)
                continue
            with pysam.FastxFile(fa_) as fh_:
                first = next(iter(fh_), None)
            tagged = first is not None and "groups=" in (first.comment or "")
            n_ = pool.add_foreign_fasta(smp, fa_, groups=groups_ if tagged else None, workdir=fwd, index=False)
            print(f"foreign hits: {n_} read(s) of {smp} from {fa_}" + (f" (groups {','.join(groups_)})" if tagged else ""),
                  file=sys.stderr)
        pool.index_foreign()                      # one index over every file

    def _side_open(res, side: str) -> bool:
        """Can this side of an unclosed walk still grow from another sample's reads? Not when it landed at its
        partner, walked off into the host, was cut as a self copy, or does not exist (the other side of a one-sided
        walk); nor when the brake stopped it (its own reads over the tip already exceed the cap: a foreign read
        changes no count, the walk would stop at the same tip) or its budget ran out (max_rounds / max_len)."""
        if res.one_sided and res.one_sided != side:
            return False
        if side in res.landed:
            return False
        reason = res.status
        if not res.one_sided:
            m = re.search(r"(?:^|\+)([^+()]*)\(" + side + r"\)", reason)
            if m:
                reason = m.group(1)
        return not (reason.startswith("enters_reference") or reason in (
            "absent", "landed", "self_copy", "bridged", "reentry_both", "shared_sequence", "max_rounds", "max_len"))

    def _tip_target(c, side: str, pos, seed: str):
        """A walk's tip as a screening target: the last tip_len bases of the walk (R; the first, L) with the host flank
        beside it when the walk is shorter (a read crossing the junction into the walk reaches its novel part), and the
        novel interval in the pool's target naming (finddel.pool.target_novel)."""
        span = a.tip_len + 2000
        if side == "R":
            fl = (ref.idx.seq(c, max(0, pos - 2000), pos) or "") if pos is not None else ""
            t = (fl + seed)[-span:]
            return t, max(0, len(t) - len(seed)), len(t)
        fr = (ref.idx.seq(c, pos, pos + 2000) or "") if pos is not None else ""
        t = (seed + fr)[:span]
        return t, 0, min(len(seed), len(t))

    def _xs_walkable(pair_in, os_in):
        walk_p = [i for i, v in pair_in.items() if len(v[2]) >= 200 and len(v[3]) >= 200]
        walk_o = [i for i, v in os_in.items() if v is not None and len(v[3]) >= 200]
        contigs = sorted({sites[i][0] for i in walk_p} | {os_sites[i][0] for i in walk_o})
        return walk_p, walk_o, contigs

    def _xs_tips(pair_in, os_in, prewalk, prewalk_os, first: bool):
        """The screening targets of one pass: (key, target name, target, novel a, novel b, the walk's tip as the walk
        recruits with it). Pass 1: every walkable site's trimmed seeds (and the exact inserts); later passes: the open
        sides of the walks that did not close."""
        walk_p, walk_o, contigs = _xs_walkable(pair_in, os_in)
        out_ = []
        for i in walk_p:
            c, st, en = sites[i]
            res = prewalk.get(i)
            if not first and (res.bridged is not None or res.status == "reentry_both"):
                continue
            for side, pos in (("R", st), ("L", l_ref[i])):
                if not first and not _side_open(res, side):
                    continue
                seed = (pair_in[i][2] if side == "R" else pair_in[i][3]) if first else (res.seed_r if side == "R" else res.seed_l)
                t, na, nb = _tip_target(c, side, pos, seed)
                out_.append(((i, side), f"tip:{c}:{st}-{en}{side}:{i}", t, na, nb,
                             seed[-a.tip_len:] if side == "R" else seed[:a.tip_len]))
        for i in walk_o:
            c, st, en = os_sites[i]
            side, j, p_, seed0, _ = os_in[i]
            res = prewalk_os.get(i)
            if not first and not _side_open(res, side):
                continue
            seed = seed0 if first else (res.seed_r if side == "R" else res.seed_l)
            t, na, nb = _tip_target(c, side, p_, seed)
            out_.append(((("os", i), side), f"tip:{c}:{j}{side}:{i}", t, na, nb,
                         seed[-a.tip_len:] if side == "R" else seed[:a.tip_len]))
        if first:
            for x_, r in exact.iterrows():
                seq_ = by_id.get(str(r.alt_seq), "")
                if r["type"] == "DUP" or not seq_ or str(r.contig) not in contigs:
                    continue
                c, st, en = str(r.contig), int(r.start), int(r.end)
                fl = ref.idx.seq(c, max(0, st - 2000), st) or ""
                fr = ref.idx.seq(c, en, en + 2000) or ""
                out_.append((None, f"tip:{c}:{st}-{en}ins:{x_}", fl + seq_ + fr, len(fl), len(fl) + len(seq_), ""))
        return out_

    def _xs_write(path: str, tips, contigs):
        """targets.fa in the pool's target naming: every host contig whole (`host:<contig>`, the strain test), every tip
        `tip:<contig>:<site>` with its novel interval."""
        with open(path, "w") as fh_:
            for c in contigs:
                fh_.write(f">host:{c}\n{ref.idx.seq(c) or ''}\n")
            for _, name, t, na, nb, _ in tips:
                fh_.write(f">{name} novel={na}-{nb}\n{t}\n")

    def _cross_sample_passes(pair_in, os_in, walk_pair, walk_os):
        """Part C3: the screening passes of --pool-sources over every walk of the run (see the comment below)."""
        sources = []
        with open(a.pool_sources) as fh_:
            for line in fh_:
                f_ = line.rstrip("\n").split("\t")
                if line.startswith("#") or len(f_) < 2 or not f_[0]:
                    continue
                if f_[0] == pool.sample:
                    print(f"cross-sample: source {f_[0]} is this run's own sample: skipped", file=sys.stderr)
                    continue
                sources.append((f_[0], f_[1]))
        prewalk, prewalk_os, secs = {}, {}, {}
        walk_p, walk_o, contigs = _xs_walkable(pair_in, os_in)
        if not sources or not contigs:
            return prewalk, prewalk_os, secs
        def _walk_all(keys):
            for k in keys:
                t1 = time.time()
                if isinstance(k, tuple) and k[0] == "os":
                    i = k[1]
                    side, _, p_, seed, own_t = os_in[i]
                    prewalk_os[i] = walk_os(i, side, p_, seed, own_t)
                else:
                    i = k
                    r_t, l_t, s_r, s_l = pair_in[k][0], pair_in[k][1], pair_in[k][2], pair_in[k][3]
                    prewalk[i] = walk_pair(i, s_r, s_l, r_t, l_t)
                secs[k] = time.time() - t1

        sdir = os.path.join(fwd, "screen")
        os.makedirs(sdir, exist_ok=True)
        n_pass = max(1, a.cross_sample_iterations)
        for k in range(1, n_pass + 1):
            tips = _xs_tips(pair_in, os_in, prewalk, prewalk_os, k == 1)
            if not tips:
                print(f"cross-sample pass {k}: no walk is open: stop", file=sys.stderr)
                break
            tfa = os.path.join(sdir, f"pass{k}.targets.fa")
            _xs_write(tfa, tips, contigs)
            before = pool.foreign_ids()
            t1 = time.time()
            summ = pool.add_sources(sources, tfa, workdir=fwd, n_threads=a.threads, strain_min_reads=a.strain_min_reads)
            new = pool.foreign_ids() - before
            for smp, d_ in summ.items():
                gs = "; ".join(f"{g}: {v['reason']}" for g, v in d_.get("groups", {}).items())
                print(f"cross-sample pass {k}: {smp}: {d_.get('new_targets', 0)} new target(s), {d_.get('hits', 0)} hit read(s), "
                      f"kept {d_.get('kept', 0)} ({gs})", file=sys.stderr)
            print(f"cross-sample pass {k}: {len(tips)} tip(s) and {len(contigs)} host contig(s) screened in "
                  f"{time.time() - t1:.1f}s, {len(new)} new read(s) from {len(sources)} source(s)", file=sys.stderr)
            if k == 1:
                # every site is walked once here, with whatever the pool holds now
                _walk_all(walk_p + [("os", i) for i in walk_o])
                if not new and not pool.foreign_ids():
                    print("cross-sample: no source added a read: stop", file=sys.stderr)
                    break
                continue
            if not new:
                print("cross-sample: no source added a read: stop", file=sys.stderr)
                break
            # re-walk only the sites whose open tips recruit a read this pass added
            again = []
            for key, _, _, _, _, wt in tips:
                site = key[0]
                if site in again or not wt:
                    continue
                hit_ = pool.recruit(wt, min_match=min(1000, len(wt)))
                if any(rid in new for rid, _ in hit_):
                    again.append(site)
            print(f"cross-sample pass {k}: {len(again)} site(s) re-walked", file=sys.stderr)
            _walk_all(again)
        return prewalk, prewalk_os, secs

    def _xs(res, crossing=None, crossing_f=None, polish_foreign=()) -> str:
        """C5: `cross_sample_field` of a walk (its used reads, carrier depth) and of its polish."""
        if res is None:
            return ""
        return cross_sample_field(res.used, pool, crossing, crossing_f, res.carrier_depth, polish_foreign)

    # cross-sample recruitment (part C3, 2026-10-09): other samples' raw reads join the pool for EXTENSION only (they
    # never vote: extend.is_own). Live sources are screened in batches, never per stalled tip: pass 1 streams every
    # source once past the seeds' tips (+ the host contigs for the strain test) before any walk; every site is then
    # walked; each later pass streams the tips of the walks that did not close and re-walks only the sites whose tips
    # recruit a read the pass added; the passes stop when no source adds a read, or after --cross-sample-iterations.
    # The pairing of walked one-sided sides and every row rewrite below run once, on the final walks.
    pair_in, os_in, prewalk, prewalk_os, walk_secs = {}, {}, {}, {}, {}
    if getattr(a, "cross_sample_targets", None):
        # the batch recipe (bench/screen_sources.sh): write this contig run's pass-1 targets and stop before any walk
        pin = {i: _pair_inputs(i) for i in sites}
        oin = {i: _os_inputs(i) for i in os_sites}
        _, _, contigs_ = _xs_walkable(pin, oin)
        tips_ = _xs_tips(pin, oin, {}, {}, True)
        _xs_write(a.cross_sample_targets, tips_, contigs_)
        print(f"cross-sample targets: {len(tips_)} tip(s) and {len(contigs_)} host contig(s) -> {a.cross_sample_targets}",
              file=sys.stderr)
        if fa is not None:
            fa.close()
        return 0
    if xs_live:
        pair_in = {i: _pair_inputs(i) for i in sites}
        os_in = {i: _os_inputs(i) for i in os_sites}
        prewalk, prewalk_os, walk_secs = _cross_sample_passes(pair_in, os_in, _walk_pair, _walk_os)
    elif a.threads > 1 and hasattr(pool, "recruit") and not pool.low_mem:
        # the walks in forked workers (the whole-pool index is read-only; the low-memory pool refills its candidate
        # subpool as the walks go, and the live cross-sample passes walk between their screens: both stay serial).
        # The walk arguments are the loop's own (`_pair_inputs` / `_os_inputs`), the rows it would walk the same.
        pair_in = {i: _pair_inputs(i) for i in sites}
        os_in = {i: _os_inputs(i) for i in os_sites}
        pair_args = {i: (v[2], v[3], v[0], v[1]) for i, v in pair_in.items() if len(v[2]) >= 200 and len(v[3]) >= 200}
        os_args = {i: (v[0], v[2], v[3], v[4]) for i, v in os_in.items() if v is not None and len(v[3]) >= 200}
        if len(pair_args) + len(os_args) > 1:
            if fa is not None:
                fa.flush()
            prewalk, prewalk_os, walk_secs, pre_ = _walks_in_workers(pool, ref, _walk_pair, _walk_os, _pre_closure,
                                                                     pair_args, os_args, a.threads)
            for i, (seq_, pol_, closed_, ids_) in pre_.items():
                if pol_ is not None:
                    pre_polish[(i, seq_)] = pol_
                pre_match[(closed_, frozenset(prewalk[i].recruited))] = ids_

    n_split = 0
    split = []
    walked = {}          # row -> (ExtendResult, R reads, L reads, closed): the walks, for re-pairing across rows
    partial_fa = {}      # row -> ([PARTIAL records], {side: REFUSED record}) of an unclosed walk, written after re-pairing
    for i, (c, st, en) in sites.items():
        r_tails, l_tails, seed_r, seed_l, raw_r, raw_l, names_r, names_l = pair_in[i] if i in pair_in else _pair_inputs(i)
        t_ = str(cand.at[i, "type"]); pb_ = str(cand.at[i, "paired_by"])
        # a side whose seed trimming took below 200 bp IS the reference flank (what is left is the clip's unaligned
        # edge before the re-entry block); a seed short before any trimming is material too short to walk from (543_C
        # INS_6's 106 bp consensus tail). Per side: a split-back row carries its OWN side's tail, and vcf_out's M13 drop
        # reads that tail, not the pair's status (circle_s3 260589: a 7,161 bp L seed beside an R side trimmed to nothing)
        flank_r = ref is not None and len(seed_r) < 200 <= raw_r
        flank_l = ref is not None and len(seed_l) < 200 <= raw_l
        if len(seed_r) < 200 or len(seed_l) < 200:
            dissolved = flank_r or flank_l
            cand.at[i, "status"] = ("tails are reference flank after trimming" if dissolved else
                                    f"seeds R/L {len(seed_r)}/{len(seed_l)} bp after trimming: shorter than the 200 bp a walk starts from"
                                    if ref is not None else f"seeds R/L {len(seed_r)}/{len(seed_l)} bp, no reference: no walk")
            write_partial(fa, cand, i, r_tails, l_tails)
            res = None
        else:
            t1 = time.time()
            res = prewalk[i] if i in prewalk else _walk_pair(i, seed_r, seed_l, r_tails, l_tails)
            t1 -= walk_secs.get(i, 0.0)              # a walk made before the loop (cross-sample passes) keeps its time
            _collect(res.recruited, f"{c}:{st}-{en}", str(cand.at[i, "allele"]) if isinstance(cand.at[i, "allele"], str) else "")
            n_decoy = sum(1 for r in res.used if a.decoy_prefix and r.startswith(a.decoy_prefix))
            cd = res.carrier_depth
            if getattr(res, "freq_est", None) is not None:
                cand.at[i, "freq_est"] = round(res.freq_est, 3)
            print(f"  extend {c}:{st}-{en}: {res.rounds} rounds, {len(res.used)} reads used, carrier depth R/L "
                  f"{cd.get('R')}/{cd.get('L')}" + (f" incl. {res.circle_depth} circle copies" if res.circle_depth else "")
                  + (f" ({n_decoy} decoys)" if a.decoy_prefix else "") + f", {time.time()-t1:.1f}s", file=sys.stderr)
            refused_notes = []
            done_seq = _done_seq(res)
            walked[i] = (res, names_r, names_l, done_seq is not None)
            if done_seq is not None:
                how = (f"overlap {res.bridged.overlap} dangle={res.bridged.dangle_r},{res.bridged.dangle_l}"
                       + (f" flank={res.bridged.flank_dangle_r},{res.bridged.flank_dangle_l}"     # M34: a walk entered the host flank
                          if res.bridged.flank_dangle_r or res.bridged.flank_dangle_l else "") if res.bridged
                       else f"reference re-entry at both partner breakpoints, {res.reentry_note}")
                closed = _closure(i, done_seq, how, res)
                _collect_matching(closed, f"{c}:{st}-{en}", "insert", exclude=set(res.recruited))
                pm = _partner_match(c, st, closed)
                if pm is not None:
                    cand.at[i, "partner_match"] = f"{pm[0]},{pm[1]}"
            else:
                cand.at[i, "ins_size"] = res.lower_bound
                if t_ == "INS_PAIR":
                    cand.at[i, "size"] = res.lower_bound
                cand.at[i, "status"] = (f"unbridged: {res.status} after {res.rounds} rounds (seeds {len(res.seed_r)}+{len(res.seed_l)})"
                                        + (f"; own-read consensus (freq {res.freq_est:.2f})" if _low_freq(res) else ""))
                if xs_on:
                    cand.at[i, "cross_sample"] = _xs(res)
                refused_notes += [n_ for _, _, n_ in res.refused]
                if fa:
                    # read= names the row (vcf_out.owned_partials: a row takes only its own tails). Written after the
                    # re-pairing below: a walk another row's closure takes is no partial seed and no refused landing
                    rid_ = next((x for x in str(cand.at[i, "reads"]).split(",") if x and x != "nan"), "")
                    partial_fa[i] = ([f">{c}:{st}-{en} {t_} PARTIAL side=R len={len(res.seed_r)} rounds={res.rounds} read={rid_}\n{res.seed_r}\n",
                                      f">{c}:{st}-{en} {t_} PARTIAL side=L len={len(res.seed_l)} rounds={res.rounds} read={rid_}\n{res.seed_l}\n"],
                                     # a landing the other side did not corroborate (round 14): kept for review, never an ALT
                                     {side_: f">{c}:{st}-{st} INS REFUSED side={side_} len={len(seq_)} reason=no_{'L' if side_ == 'R' else 'R'}_walk_re-enters\n{seq_}\n"
                                      for side_, seq_ in res.landed.items()})
            for side_ in res.anchored:
                refused_notes.append(f"{side_} seed is a repeat copy, walked anchored in its reference flank")
            for rnd_, ov_, merged_, _sum_, why_ in res.refused_overlaps:
                refused_notes.append(f"overlap of {ov_} bp in round {rnd_} lies {why_}: refused (merged {merged_} bp)")
            if refused_notes:
                cand.at[i, "status"] = f"{cand.at[i, 'status']}; refused: " + "; ".join(refused_notes)
            if done_seq is None and res.cut_tips:
                # ont: the walk's last bases were one read's private end (`extend._private_tip`): said, with the read
                # (a closed walk says it in its closure's status, `_closure`)
                cand.at[i, "status"] = f"{cand.at[i, 'status']}; {_cut_tips_note(res)}"
            print(f"{c}:{st}-{en}: {cand.at[i, 'status']}; log={res.log}", file=sys.stderr)
            if done_seq is not None:
                continue
        # a pair big-events nominated by geometry alone that no walk joined - no closure, and no walk landed at the
        # partner breakpoint - is the one-sided breakpoints it was made of (round 18 (c), and (v) / M55's tentative
        # pairs, now one rule: "no walk of this pair produced a two-sided path"). 2678_C 602274: one host read paired
        # 1.7 kb away with six reads of another genome into a 7-read LOWER_BOUND replacement. A pair sharing a junction
        # with another allele's pair is proved by its FREE side's walk only ((v): the shared side's landing is the
        # other pair's evidence, near s3 228251).
        if not _nominated(t_, pb_):
            continue
        free = str(cand.at[i, "shared_free"]) if pb_ == "shared" else ""
        if res is not None and (free in res.landed if free else res.landed):
            continue
        jr_, jl_ = site_junc[i]
        r_at = jr_ if jr_ is not None else (st if t_ == "INS_PAIR" else st - 1)
        l_at = jl_ if jl_ is not None else (st + 1 if t_ == "INS_PAIR" else en + 1)
        how_ = {"tsd": "paired by target-site-duplication geometry", "shared": "paired with a junction another pair holds"}.get(pb_, "paired by distance")
        note = f"{cand.at[i, 'status']}; {how_} and no walk joins the two junctions: reported as one-sided breakpoints"
        far = res.far_anchor if res is not None else {}
        split.append((i, {col: cand.at[i, col] for col in cand.columns}, note,
                      [("R", r_at, names_r, res.seed_r if res is not None else ("" if flank_r else seed_r), far.get("R")),
                       ("L", l_at, names_l, res.seed_l if res is not None else ("" if flank_l else seed_l), far.get("L"))]))
    # one-sided breakpoints are walked (part A, shuai 2026-10-09), then every walked one-sided side is paired by the
    # walks (part B); see `_walk_one_sided` / `_pair_walked_sides`
    os_walked = _walk_one_sided()
    drop_b, side_only_b = _pair_walked_sides(os_walked)
    # re-pairing (2026-10-07, mins f_40k_45k / repeat arena A7): several pair rows at the SAME two junctions are the
    # alleles of one site, which big-events paired by distance - a tie at distance 0 that the distance cannot break.
    # Every R walk of the site is tried against every other row's L walk by the walks' own closure rule
    # (`extend.rejoin_walks`); a closure takes the row of its R walk with the L walk's reads. The pairing was a tie,
    # not evidence, so each side no closure took is the one-sided breakpoint it was made of, whichever side that is:
    # a row whose L walk another closure took keeps its R side, and a row whose R walk closed with another row's L
    # walk keeps its own L side (its L reads and walk are another allele's; D7 review 2026-10-08). Only rows paired
    # by DISTANCE are re-paired: a pair made by tail evidence (`shared`) or by TSD geometry is a claim of that
    # evidence, and re-pairing it would join one element's walks across several rows and write it once per row.
    from .extend import rejoin_walks
    from .signals import REP_MIN
    open_ = [i for i, (_, _, _, closed_) in walked.items() if not closed_ and str(cand.at[i, "type"]) in ("INS_PAIR", "REP_PAIR")
             and str(cand.at[i, "paired_by"]) == "distance"]
    # the alleles of one site sit at their own reads' junctions, a base or two apart (round 18 (b)): one site = the
    # same type with both junctions within junction noise
    groups_: list = []
    for i in open_:
        c_, st_, _ = sites[i]
        g = next((g for g in groups_ if all(sites[k][0] == c_ and str(cand.at[k, "type"]) == str(cand.at[i, "type"])
                                            and abs(sites[k][1] - st_) <= REP_MIN and abs(l_ref[k] - l_ref[i]) <= REP_MIN
                                            for k in g)), None)
        if g is None:
            groups_.append([i])
        else:
            g.append(i)
    n_rejoined = 0
    taken_r, taken_l = set(), set()          # rows whose R / L walk a re-paired closure holds
    side_only = []                           # (row before re-pairing, note, sides): a side kept BESIDE its row's closure
    for rows_ in groups_:
        if len(rows_) < 2:
            continue
        c, _, _ = sites[rows_[0]]
        t_ = str(cand.at[rows_[0], "type"])
        tries = []
        for i in rows_:
            for j in rows_:
                if i == j:
                    continue
                rj = rejoin_walks(walked[i][0], walked[j][0], pool, ref=ref, contig=c, a_pos=sites[i][1], closure_min=a.closure_reads,
                                  l_junction=l_ref[j], min_identity=a.min_identity)
                if rj is not None:
                    rank = (0, 0) if rj.status == "reentry_both" else (1, -rj.bridged.overlap)
                    tries.append((rank, i, j, rj))
        used_r, used_l = set(), set()
        orig = {k: (sites[k], l_ref[k], site_junc[k], cand.at[k, "junction_l"] if "junction_l" in cand.columns else None,
                    walked[k][2]) for k in rows_}
        base_ = {k: {col: cand.at[k, col] for col in cand.columns} for k in rows_}   # each row before a closure rewrites it
        for _, i, j, rj in sorted(tries, key=lambda t: t[0]):
            if i in used_r or j in used_l:
                continue
            used_r.add(i); used_l.add(j)
            res_i, nr_i, _, _ = walked[i]
            nl_j = orig[j][4]
            st, en = orig[i][0][1], orig[j][0][2]
            # the closure lies between THIS row's R junction and the other row's L junction (its flank, its att core)
            sites[i] = (c, st, en)
            cand.at[i, "end"] = en
            if "junction_l" in cand.columns:
                cand.at[i, "junction_l"] = orig[j][3]
            l_ref[i] = orig[j][1]
            jr_i, jl_j = orig[i][2][0], orig[j][2][1]
            site_junc[i] = (jr_i, jl_j)
            tsd_core[i] = ((ref.idx.seq(c, jl_j - 1, jr_i) or "").upper()
                           if t_ == "INS_PAIR" and ref is not None and jr_i is not None and jl_j is not None and jl_j <= jr_i else "")
            names = list(dict.fromkeys(nr_i + nl_j))
            cand.at[i, "reads"] = ",".join(names[:MAX_READ_NAMES])
            cand.at[i, "support"] = len(names)
            cand.at[i, "support_l"], cand.at[i, "support_r"] = len(nr_i), len(nl_j)
            how = (f"overlap {rj.bridged.overlap} dangle={rj.bridged.dangle_r},{rj.bridged.dangle_l}" if rj.bridged
                   else f"reference re-entry at both partner breakpoints, {rj.reentry_note}")
            how = (f"re-paired: this row's R walk with the L walk of the {t_} row at "
                   f"{orig[j][0][1]}-{orig[j][0][2]} (the site's alleles were paired by distance, a tie); {how}")
            closed = _closure(i, rj.bridged.seq if rj.bridged else rj.reentry_seq, how, rj)
            _collect_matching(closed, f"{c}:{st}-{en}", "insert", exclude=set(rj.recruited))
            pm = _partner_match(c, st, closed)
            if pm is not None:
                cand.at[i, "partner_match"] = f"{pm[0]},{pm[1]}"
            walked[i] = (res_i, nr_i, nl_j, True)
            n_rejoined += 1
            print(f"{c}:{st}-{en}: {cand.at[i, 'status']}", file=sys.stderr)
        taken_r |= used_r; taken_l |= used_l
        split = [s for s in split if s[0] not in used_r]
        for j in used_l - used_r:
            # the row's L walk is another closure's; its R side is the one-sided breakpoint it was made of
            res_j, nr_j, _, _ = walked[j]
            jr_, _ = orig[j][2]
            st_j = orig[j][0][1]
            r_at = jr_ if jr_ is not None else (st_j if t_ == "INS_PAIR" else st_j - 1)
            split = [s for s in split if s[0] != j]
            note = (f"{cand.at[j, 'status']}; its L walk closes another row's R walk at the same junctions: the R side "
                    f"is reported as a one-sided breakpoint")
            split.append((j, {col: cand.at[j, col] for col in cand.columns}, note,
                          [("R", r_at, nr_j, res_j.seed_r, res_j.far_anchor.get("R"))]))
        for i in used_r - used_l:
            # the mirror: the row's R walk closed with another row's L walk and the row holds that closure now; its
            # own L walk no closure took is the one-sided breakpoint it was made of (kept beside the closure row)
            res_i = walked[i][0]
            _, jl_ = orig[i][2]
            st_i, en_i = orig[i][0][1], orig[i][0][2]
            l_at = jl_ if jl_ is not None else (st_i + 1 if t_ == "INS_PAIR" else en_i + 1)
            note = (f"{base_[i]['status']}; its R walk closes another row's L walk at the same junctions: the L side "
                    f"is reported as a one-sided breakpoint")
            side_only.append((base_[i], note, [("L", l_at, orig[i][4], res_i.seed_l, res_i.far_anchor.get("L"))]))
    if n_rejoined:
        print(f"{n_rejoined} closure(s) by re-pairing the walks of pair rows at the same junctions", file=sys.stderr)
    for i, (parts, refused_) in partial_fa.items():
        if walked[i][3]:
            parts = []                                   # closed by re-pairing: its walks are an ALT now
        for rec in parts:
            fa.write(rec)
        for side_, rec in refused_.items():
            if (side_ == "R" and i in taken_r) or (side_ == "L" and i in taken_l):
                continue                                 # this landing closes another row's pair
            fa.write(rec)
    # each read counts where it belongs: a side whose reads another row holds (the partner a shared pair borrowed)
    # does not come back as a breakpoint of its own
    drop = [i for i, *_ in split] + drop_b
    held = set()
    for j in cand.index.difference(drop):
        held.update(x for x in str(cand.at[j, "reads"]).split(",") if x)
    for r in added_rows:
        held.update(x for x in str(r.get("reads", "")).split(",") if x)
    for i, base, note, sides in split + [(None, *x) for x in side_only + side_only_b]:
        for side, at, names, tail, far_ in sides:
            names = [x for x in names if x not in held]
            if names:
                added_rows.append(_one_sided(base, side, at, names, tail, far_, note))
        n_split += i is not None
    if n_split:
        print(f"{n_split} pair(s) nominated by geometry stay one-sided breakpoints (no walk joins the junctions)", file=sys.stderr)
    if fa:
        fa.close()
    # the reads recruited from the pool, once and for all: <out>.recruited.tsv (which site / side / round each read
    # supports) and <out>.recruited.fa (their sequences), so review or any later step never has to find them again
    rec_base = a.recruited or re.sub(r"\.tsv$", "", a.out) + ".recruited"
    seen = {}
    for row in recruited_rows:
        seen.setdefault(row[0], []).append(row)
    with open(rec_base + ".tsv", "w") as fh:
        # C5: with cross-sample sources each read names its sample (a site tail is this sample's)
        fh.write("read\tsite\tallele\tside\tround\tidentity\tmatch_len\tfull_tip\tchosen\tsource" + ("\tsample" if xs_on else "") + "\n")
        for rid, rows in seen.items():
            src = "site_tail" if rid.startswith(("tail:", "tailR:", "tailL:")) else "pool"
            smp_ = (f"\t{pool.sample if src == 'site_tail' else pool.sample_of(rid)}") if xs_on else ""
            for row in rows:
                fh.write("\t".join(map(str, row)) + f"\t{src}{smp_}\n")
    pool_ids = [rid for rid in seen if not rid.startswith(("tail:", "tailR:", "tailL:"))]
    n_written = 0
    with open(rec_base + ".fa", "w") as fh:
        for chunk in range(0, len(pool_ids), 500):
            ids = pool_ids[chunk:chunk + 500]
            seqs = pool.get(ids) if hasattr(pool, "get") else {k: pool[k] for k in ids if k in pool}
            for rid in ids:
                s_ = seqs.get(rid)
                if not s_:
                    continue
                where = ";".join(sorted({f"{r[1]}|{r[3]}" for r in seen[rid]}))
                fh.write(f">{rid} sites={where} chosen={int(any(r[8] for r in seen[rid]))}\n{s_}\n")
                n_written += 1
    print(f"recruited reads: {len(seen)} ({n_written} pool reads written to {rec_base}.fa; table {rec_base}.tsv)", file=sys.stderr)
    if not a.legacy_pool:
        print(f"pool stats: {pool.stats()}", file=sys.stderr)
    if drop:
        cand = cand.drop(index=drop)
    n_empty = int((cand.support <= 0).sum())
    if n_empty:
        print(f"dropped {n_empty} row(s) left without supporting reads by the extension", file=sys.stderr)
        cand = cand[cand.support > 0]
    if added_rows:
        cand = pd.concat([cand, pd.DataFrame(added_rows)], ignore_index=True)
        from .candidates import _number_alleles
        cand = _number_alleles(cand)
    print(f"extend total {time.time()-t0:.1f}s", file=sys.stderr)
    cand.to_csv(a.out, sep="\t", index=False)
    return 0


def cmd_refine(a: argparse.Namespace) -> int:
    """Re-align one supporting read per breakpoint: repeat verdict + exact boundaries (finddel/refine.py)."""
    import time
    from .refine import refine_table
    t0 = time.time()
    from .signals import load_sa_identities
    load_sa_identities(a.bam)                        # ont: the Refiner's junction queries judge SA entries (saidentity), before its workers fork
    pool = open_pool(a, a.out + ".pool", tag="[refine] pool")
    if pool is None:
        print("[refine] no --pool-fastq / --reuse-pool: the linker's M145 context test has no reads and refuses nothing", file=sys.stderr)
    df = refine_table(a.table, a.ref, a.bam, a.out, threads=a.threads, anchor_len=a.anchor_len, min_anchor=a.min_anchor,
                      repeat_margin=a.repeat_margin, max_reads=a.max_reads, max_shift=a.max_shift, min_identity=a.min_identity,
                      ins_fastas=a.ins_fasta, min_support=a.min_support, pool=pool)
    if len(df):
        counts = df.refine_status.value_counts().to_dict()
        moved = int(((df.start != df.orig_start) | (df.end != df.orig_end)).sum())
        hap = f", junction graph {df.graph_status.value_counts().to_dict()}" if "graph_status" in df.columns else ""
        print(f"refine: {len(df)} rows, status {counts}, coordinates changed for {moved} rows{hap}, {time.time()-t0:.1f}s -> {a.out}", file=sys.stderr)
    return 0


def open_pool(a: argparse.Namespace, default_workdir: str, fastq_sample=None, reuse_sample=None, tag: str = "pool"):
    """The read pool of a stage (finddel/pool.py ReadPool), ONE way for every stage that asks the reads
    (extend's walks, the M145 context test of big-events / refine / extend, vcf's circle test): --pool-fastq = ALL
    raw reads of the sample, indexed into --workdir (default `default_workdir`; a pool directory a later stage
    reuses), else --reuse-pool = <dir>/pool.fa built by an earlier stage, else None. Low-mem: the candidate subpool
    goes into THIS run's workdir, never into the (shared, maybe read-only) pool directory."""
    from .pool import ReadPool
    fq, reuse = getattr(a, "pool_fastq", None), getattr(a, "reuse_pool", None)
    if not ((fq and not fq.endswith(".pool")) or reuse):
        return None
    lm = getattr(a, "low_mem", False)
    wd = getattr(a, "workdir", None) or default_workdir
    if fq and not fq.endswith(".pool"):
        pool = ReadPool.from_fastq(fq, wd, n_threads=a.threads, low_mem=lm, sample=fastq_sample or "own")
        print(f"{tag}: ALL {pool.n} reads from {fq} indexed in {pool.index_seconds}s ({wd})", file=sys.stderr)
    else:
        pool = ReadPool(os.path.join(reuse, "pool.fa"), n_threads=a.threads, low_mem=lm, cand_dir=wd if lm else None,
                        sample=reuse_sample)
        print(f"{tag}: reused {pool.n} reads from {reuse}, index {pool.index_seconds}s", file=sys.stderr)
    return pool


def _circle_tester(a: argparse.Namespace):
    """The circle test's read pool (finddel/circle.py): --reuse-pool (a pool built by extend: <dir>/pool.fa) or
    --pool-fastq (ALL reads of the sample, indexed into --workdir); None without either."""
    pool = open_pool(a, (getattr(a, "out", None) or a.out_dir) + ".pool", tag="[circle] pool")
    if pool is None:
        return None
    import pysam
    from .circle import CircleTester
    return CircleTester(pool, pysam.FastaFile(a.ref), min_support=a.min_support, threads=a.threads)


def cmd_vcf(a: argparse.Namespace) -> int:
    from .vcf_out import write_vcf
    if os.path.exists(a.table + ".ins.fa"):
        # sequences refine wrote beside its table (M67 merged net-claim records): part of the input by contract
        a.ins_fasta = (a.ins_fasta or []) + [a.table + ".ins.fa"]
    n = write_vcf(a.table, a.ref, a.out, sample=a.sample, min_support=a.min_support, ins_fastas=a.ins_fasta,
                  baseline_identity=a.baseline_identity, include_low_identity=not a.drop_low_identity, bam_path=a.bam,
                  homolog_identity=a.homolog_identity, homolog_coverage=a.homolog_coverage,
                  depth_check_min=a.depth_check_min, circle=_circle_tester(a))
    print(f"wrote {n} records to {a.out}", file=sys.stderr)
    return 0


def cmd_circle(a: argparse.Namespace) -> int:
    """The circle test on finished VCFs (finddel/circle.py annotate_vcf): runs whose pool was not kept. With --reads the
    pool is only the candidate reads of the VCFs' junction cores (circle.candidate_pool)."""
    import pysam
    from .circle import CircleTester, annotate_vcfs, candidate_pool
    if len(a.vcf) > 1 and not a.out_dir:
        raise SystemExit("finddel circle: several VCFs need --out-dir")
    if a.reads:
        fa = pysam.FastaFile(a.ref)
        pool, n_cores, n_cand = candidate_pool(a.vcf, fa, a.reads, a.workdir or (a.out_dir or a.out) + ".circle_pool", a.threads)
        print(f"[circle] {n_cores} junction cores, {n_cand} candidate reads from {a.reads}", file=sys.stderr)
        tester = CircleTester(pool, fa, min_support=a.min_support, threads=a.threads)
    else:
        tester = _circle_tester(a)
        if tester is None:
            raise SystemExit("finddel circle needs --reads, --reuse-pool or --pool-fastq")
    if a.out_dir:
        os.makedirs(a.out_dir, exist_ok=True)
    # every VCF of the sample tested together: a read counts for the element it fits best (circle.test_many)
    pairs = [(v, os.path.join(a.out_dir, os.path.basename(v)) if a.out_dir else a.out) for v in a.vcf]
    counts = annotate_vcfs(pairs, tester)
    print(f"[circle] {len(pairs)} VCF(s): " + (", ".join(f"{k} {n}" for k, n in sorted(counts.items())) or "no record tested"), file=sys.stderr)
    return 0


def cmd_annotate(a: argparse.Namespace) -> int:
    """Classify the sequence of every reported InDel (bakta + geNomad) into one table (finddel/annotate.py)."""
    import pandas as pd
    from .annotate import annotate
    prof = annotate(a.vcf, a.ref, a.out, workdir=a.workdir, threads=a.threads, genes_out=a.genes_out,
                    include_bnd=a.include_bnd, min_len=a.min_len, bakta_bin=a.bakta_bin, bakta_db=a.bakta_db,
                    genomad_bin=a.genomad_bin, genomad_db=a.genomad_db, genomad_splits=a.genomad_splits,
                    skip_bakta=a.skip_bakta, skip_genomad=a.skip_genomad, rerun_bakta=a.rerun_bakta,
                    rerun_genomad=a.rerun_genomad, skip_markers=a.skip_markers, marker_hmms=a.marker_hmms,
                    marker_table=a.marker_table, rerun_markers=a.rerun_markers, log=lambda m: print(m, file=sys.stderr))
    if len(prof):
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 200)
        print(prof.to_string(index=False))
    return 0


def _seed_pool(a: argparse.Namespace, tag: str):
    """The read pool of `seed-extend` / `crispr`: --pool-fastq (ALL raw reads; a library primer on the read ends is
    found and cut when the pool is built, --end-trim) or --reuse-pool. Returns (pool, stats) or (None, {})."""
    from .pool import ReadPool, detect_end_primer
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    stats = {}
    if a.pool_fastq:
        trim, primer, share = (int(a.end_trim), "", None) if a.end_trim != "auto" else detect_end_primer(a.pool_fastq)
        if a.end_trim == "auto":
            print(f"{tag} read ends: " + (f"primer {primer} on {share:.0%} of the read ends, {trim} bases cut from both ends"
                                          if trim else f"no primer (the most frequent terminal 20-mer is on {share:.2%} of the ends)"),
                  file=sys.stderr)
        stats.update(end_trim=trim, end_primer=primer)
        pool = ReadPool.from_fastq(a.pool_fastq, a.workdir or a.out + ".pool", n_threads=a.threads, end_trim=trim)
    elif a.reuse_pool:
        pool = ReadPool(os.path.join(a.reuse_pool, "pool.fa"), n_threads=a.threads)
    else:
        print(f"{tag} --pool-fastq (ALL raw reads of the sample) or --reuse-pool is required", file=sys.stderr)
        return None, {}
    print(f"{tag} pool: {pool.n} reads, index {pool.index_seconds}s", file=sys.stderr)
    return pool, stats


def cmd_crispr(a: argparse.Namespace) -> int:
    """CRISPR spacers as seeds (finddel/crispr.py): the arrays of each genome, the new spacers of its reads, the
    InDel records that hold them, the elements the spacers come from (finddel/seedwalk.py), spacer x element tables."""
    from . import crispr as cr, seedwalk as sw
    if a.manifest:
        import csv
        with open(a.manifest) as fh:
            genomes = [dict(r) for r in csv.DictReader(fh, delimiter="\t")]
    elif a.ref:
        genomes = [dict(genome=a.genome or os.path.basename(a.ref).rsplit(".", 1)[0], fa=a.ref, bam=a.bam, vcf=a.vcf)]
    else:
        print("[crispr] --manifest (genome, fa, bam, vcf of ONE sample) or --ref is required", file=sys.stderr)
        return 2
    if a.seeds == "new" and not any(g.get("bam") or g.get("vcf") for g in genomes):
        print("[crispr] new spacers need the reads on the genome (--bam / manifest column bam) or its InDel records (--vcf)", file=sys.stderr)
        return 2
    pool, stats = _seed_pool(a, "[crispr]")
    if pool is None:
        return 2
    arrays, spacers, res, rows, ref = cr.run(genomes, pool, a.out, assembly=a.assembly, seeds=a.seeds, minced_bin=a.minced_bin,
                                            min_identity=a.min_identity, max_len=a.max_len, min_support=a.min_support,
                                            threads=a.threads)
    res.stats.update(stats)
    if a.annotate:
        sw.annotate_result(res, a.out, ref, threads=a.threads, bakta_bin=a.bakta_bin, bakta_db=a.bakta_db,
                           genomad_bin=a.genomad_bin, genomad_db=a.genomad_db)
        cls = {e.id: e for e in res.elements}
        site = {s.id: s for s in res.sites}
        for r in rows:
            if r["target"] == "element":
                r["element_class"], r["boundary"] = cls[r["target_id"]].sv_class, cls[r["target_id"]].boundary
            else:
                r["boundary"] = site[r["target_id"]].boundary
    cr.write_outputs(a.out, arrays, spacers, res, rows, pool)
    st = res.stats
    print(f"[crispr] {len(genomes)} genomes, {sum(1 for x in arrays if x.status == 'clean')} clean arrays, "
          f"{sum(1 for x in spacers if x.new)} new spacers; {st['seeds']} seeds: {st.get('seeds_in_reference', 0)} in the reference, "
          f"{st['walks']} walks -> {st['elements']} elements ({st['circular']} circular), {st['seconds_total']}s -> {a.out}.targets.tsv",
          file=sys.stderr)
    return 0


def cmd_seed_extend(a: argparse.Namespace) -> int:
    """Seed-extension assembly (finddel/seedwalk.py): seeds (spacers, a marker gene, reads) -> the reads that carry
    them -> the elements those reads belong to, walked through the sample's raw reads by `extend_insertion`."""
    from . import seedwalk as sw
    pool, stats = _seed_pool(a, "[seed-extend]")
    if pool is None:
        return 2
    work = a.out + ".work"
    seeds = sw.read_seeds(a.seeds, a.seed_groups)
    keep = None
    if a.spacers:
        from .crispr import keep_protospacer as keep
    res = sw.run(seeds, pool, work, ref_fasta=a.ref, vcfs=a.vcf, keep=keep, min_identity=a.min_identity, max_len=a.max_len,
                 min_support=a.min_support, close_contigs=a.close_contigs, threads=a.threads)
    res.stats.update(stats)
    if a.annotate:
        sw.annotate_result(res, a.out, a.ref, threads=a.threads, bakta_bin=a.bakta_bin, bakta_db=a.bakta_db,
                           genomad_bin=a.genomad_bin, genomad_db=a.genomad_db)
    sw.write_outputs(res, a.out, pool)
    st = res.stats
    print(f"[seed-extend] {st['seeds']} seeds: {st.get('seeds_in_reference', 0)} in the reference, {st['seed_reads']} seed reads "
          f"({st.get('reads_in_reference', 0)} in the reference, {st['absorbed_reads']} absorbed, {st['low_depth_reads']} at low depth), "
          f"{st['walks']} walks -> {st['elements']} elements ({st['circular']} circular), {st['seconds_total']}s -> {a.out}.elements.tsv",
          file=sys.stderr)
    return 0


def cmd_repeats(a: argparse.Namespace) -> int:
    """Repeat features of one contig: Red on the contig alone, classified by self-alignment (finddel/repeats.py)."""
    from .repeats import main_cli
    return main_cli(a)


def cmd_tandem(a: argparse.Namespace) -> int:
    """Tandem arrays of one or more contigs (Tandem Repeats Finder via finddel/tandem.py): a whole-contig table in add_repeats.py's
    columns. The default pipeline does not need this stage - `finddel refine` probes every row's breakpoints
    itself (INFO TANDEM_REPEAT) and `finddel vcf` writes <vcf>.tandem.gff3; this table (or GFF3 with -o *.gff3) is for the reader and for benchmarks (evaluate.py reads
    it unchanged; the higher-order repeat goes into the note column)."""
    import pysam

    from .tandem import scan, write_gff
    fa = pysam.FastaFile(a.ref)
    contigs = [a.contig] if a.contig else ([l.strip() for l in open(a.contigs) if l.strip()] if a.contigs else list(fa.references))
    if a.out.endswith((".gff3", ".gff")):
        # GFF3 for a genome browser (Geneious / IGV), the same features `finddel vcf` writes beside its VCF
        n = write_gff(a.out, fa, contigs=contigs)
        print(f"[finddel tandem] {n} tandem repeat(s) over {len(contigs)} contig(s) -> {a.out} (GFF3)", file=sys.stderr)
        return 0
    n = 0
    with open(a.out, "w") as fh:
        fh.write("contig\tstart\tend\tlength\tkind\tfamily\tunit\tcopies\tdivergence\tstrand\tnote\n")
        for c in contigs:
            seq = fa.fetch(c).upper()
            for r in scan(seq, min_unit=a.min_unit, max_unit=a.max_unit, min_copies=a.min_copies):
                div = round(1.0 - r.identity, 4)
                hor = (f"; HOR {r.hor.start}-{r.hor.end}:{r.hor.unit}:{r.hor.copies}:{r.hor.identity:.3f}"
                       if r.hor is not None else "")
                fh.write(f"{c}\t{r.start}\t{r.end}\t{r.end - r.start + 1}\ttandem\tTR_{r.unit}x{r.copies}_{div}\t"
                         f"{r.unit}\t{r.copies}\t{div}\t+\tidentity {r.identity:.3f}{hor}\n")
                n += 1
    print(f"[finddel tandem] {n} tandem array(s) over {len(contigs)} contig(s) -> {a.out}", file=sys.stderr)
    return 0


def cmd_map(a: argparse.Namespace) -> int:
    from .mapper import run_map
    run_map(a.ref, a.reads, a.out, threads=a.threads, min_identity=a.min_identity, preset=a.preset, extra=a.extra or "")
    return 0


def cmd_map_filter(a: argparse.Namespace) -> int:
    from .mapper import filter_stream
    kept, dropped, no_idt = filter_stream(a.min_identity)
    extra = f", {no_idt} kept without identity evidence (no NM tag, no =/X CIGAR)" if no_idt else ""
    print(f"[finddel map-filter] kept {kept} alignments, dropped {dropped} (unmapped or identity < {a.min_identity}){extra}", file=sys.stderr)
    if kept and no_idt == kept:
        print("[finddel map-filter] WARNING: NO record had computable identity; the filter did nothing. "
              "Run 'samtools calmd -b <bam> <ref.fa>' first or remap with 'finddel map'.", file=sys.stderr)
    return 0


def cmd_run(a: argparse.Namespace) -> int:
    from . import pipeline
    return pipeline.run(a)


class _Parser(argparse.ArgumentParser):
    """The top-level parser: parse_args also sets the platform profile and fills the options it supplies, so every
    route to a Namespace (main, the pipeline's stage argv, tests) sees the same resolved values."""

    def parse_args(self, args=None, namespace=None):
        return _apply_profile_defaults(super().parse_args(args, namespace))


def build_parser() -> argparse.ArgumentParser:
    """The `finddel` command line (every subcommand and its options)."""
    from . import annotate as annot  # stdlib-only module: cheap to import here for the flag defaults
    p = _Parser(prog="finddel", description="Long InDel detection from long-read metagenomes")
    p.add_argument("--version", action="version", version=f"finddel {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="the whole pipeline on ONE genome: map -> signals -> big-events -> extend -> refine -> vcf "
                                   "(finddel/pipeline.py: each stage is its own `finddel <stage>` process, logs in <out>/logs)")
    r.add_argument("-r", "--ref", required=True, help="the genome under analysis: a FASTA of its contigs (ONE genome, not the whole assembly)")
    r.add_argument("-q", "--reads", help="ALL raw reads of the metagenome (FASTQ / FASTA, may be gzipped); needed unless --bam "
                                         "and --pool name an existing BAM and an existing pool")
    r.add_argument("-o", "--out", required=True, help="output folder; the result is <out>/<sample>.finddel.vcf")
    r.add_argument("-s", "--sample", help="sample name = file prefix and VCF sample column (default: the folder name of --out)")
    r.add_argument("-t", "--threads", type=int, default=8)
    r.add_argument("-b", "--bam", help="an existing `finddel map` BAM of these reads on this genome: the map stage is skipped")
    r.add_argument("-p", "--pool", help="read pool folder (default <out>/pool): built when it holds no pool, reused otherwise, "
                                        "so the genomes of one sample share one pool")
    r.add_argument("--min-identity", type=float, default=None, help="BAM cutoff of `finddel map` (default: the platform profile's, hifi 0.98)")
    r.add_argument("--analysis-identity", type=float, default=None,
                   help="identity a read needs to be evidence (signals, refine) (default: the platform profile's, hifi 0.995)")
    r.add_argument("--min-support", type=int, default=2, help="supporting reads a record needs")
    r.add_argument("--min-size", type=int, default=50, help="smallest event reported (bp)")
    r.add_argument("--low-mem", action="store_true", help="bounded-memory read pool (see extend --low-mem)")
    r.add_argument("--isolate-stages", action="store_true",
                   help="every stage its own process, each loading the pool index itself (default: the pool stages are "
                        "forks of one process that loads the index once)")
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("signals", help="extract raw InDel signals from a BAM")
    s.add_argument("bam")
    s.add_argument("--contig")
    s.add_argument("--contigs", help="file with one contig name per line (processed sequentially)")
    s.add_argument("--start", type=int)
    s.add_argument("--end", type=int)
    s.add_argument("--min-size", type=int, default=50)
    s.add_argument("--min-clip", type=int, default=200)
    s.add_argument("--min-mapq", type=int, default=20)
    s.add_argument("--min-aligned", type=int, default=500, help="skip alignments with fewer aligned bases")
    s.add_argument("--min-aligned-frac", type=float, default=0.0, help="optional: skip alignments covering less than this fraction of the read (0 = off; --min-aligned alone removes spurious short hits)")
    s.add_argument("--min-identity", type=float, default=None, help="(default: the platform profile's, hifi 0.995) ANALYSIS cutoff: alignments below this identity (event gaps excluded) are not evidence for the contig (the BAM cutoff of finddel map is separate, default 0.98)")
    s.add_argument("--ref", help="reference fasta the BAM was aligned to: a supplementary segment whose placed block has another copy on its contig (identity >= 0.95) defines no junction, like one with MAPQ < --min-mapq; the read keeps its clip (round 13). Without --ref only the MAPQ rule applies")
    s.add_argument("--seq", action="store_true", help="include clipped / inserted sequence column")
    s.add_argument("-o", "--out", help="TSV output (default: print kind counts)")
    s.set_defaults(func=cmd_signals)

    b = sub.add_parser("big-events", help="cluster signals into large-event candidates (>= --min-size)")
    b.add_argument("signals_tsv")
    b.add_argument("--bam", help="BAM (for contig lengths, to flag contig-edge clusters)")
    b.add_argument("--ref", required=True, help="reference fasta: every candidate walk is the consensus of its reads described against it (finddel/molecules.py); the signals TSV must carry sequences (`finddel signals --seq`)")
    b.add_argument("--no-xcontig", action="store_true", help="skip the alternative-contig resolution of cross-contig breakpoints")
    b.add_argument("--min-size", type=int, default=50, help="smallest event reported (bp); shuai 2026-09-17: everything >= 50 bp goes to the VCF")
    b.add_argument("--min-support", type=int, default=2, help="total supporting reads per event (shuai, 2026-09-16: 2, so single-read junctions such as library chimeras are not reported)")
    b.add_argument("--min-clip", type=int, default=2000, help="min clipped length for clip clusters")
    b.add_argument("--min-clip-support", type=int, default=1)
    b.add_argument("--bridge-pair-window", type=int, default=20000, help="max distance at which two breakpoints may be paired by tail overlap (distance-only pairing stays within 3 kb)")
    b.add_argument("--allele-identity", type=float, default=None, help="(default: the platform profile's, hifi 0.98) inserted sequences below this identity are different alleles of the site (multi-allelic insertion)")
    b.add_argument("--bridge", action="store_true", help="kept for the wrappers: the walks are always built from the reads (no-op)")
    b.add_argument("--bridge-fasta", help="write every exported sequence here (ALT alleles, PARTIAL consensus tails = the extension's seeds, FOREIGN walks)")
    b.add_argument("--threads", type=int, default=1, help="worker processes for the breakend groups of a contig (molecules.molecules_from_junctions; output identical for any value)")
    b.add_argument("--pool-fastq", help="raw reads of the sample (fasta/fastq, may be gzipped): the read pool of the M145 context test (two walks meeting inside sequence the reads carry in another context); indexed into --workdir, reused by the later stages with --reuse-pool")
    b.add_argument("--reuse-pool", help="workdir of a previously built pool (<dir>/pool.fa) instead of --pool-fastq")
    b.add_argument("--workdir", help="where the pool FASTA and index live (default: <out>.pool)")
    b.add_argument("--low-mem", action="store_true", help="bounded-memory pool (see extend --low-mem)")
    b.add_argument("--profile", help="write per-breakend-group timing and counter rows (phase walls, abpoa MSAs and bases, describe calls, junction-window outcomes, seq_is_repeat calls, worker RSS) to this TSV (molecules.PROFILE_COLUMNS; env FINDDEL_PROFILE does the same); the output does not depend on it")
    b.add_argument("-o", "--out", required=True)
    b.set_defaults(func=cmd_big_events)

    e = sub.add_parser("extend", help="iteratively extend unbridged insertion candidates with unmapped reads")
    e.add_argument("candidates", help="big-events output TSV")
    e.add_argument("signals_tsv", help="signals TSV with clip sequences (--seq)")
    e.add_argument("--bam", required=True, help="BAM including unmapped reads")
    e.add_argument("--min-support", type=int, default=1, help="candidate rows with fewer supporting reads are not extended")
    e.add_argument("--min-identity", type=float, default=None, help="(default: the platform profile's, hifi 0.99) a recruited read must agree with the seed at this identity over its whole overlap")
    e.add_argument("--max-rounds", type=int, default=50)
    e.add_argument("--max-len", type=int, default=200000, help="a pair walk's length budget: stop extending when seed_R + seed_L exceeds this")
    e.add_argument("--max-len-one-sided", type=int, default=100000, help="a one-sided walk's length budget (CLIP_R_ONLY / CLIP_L_ONLY rows, walked since 2026-10-09): stop when its single walk exceeds this (status max_len). A budget on work, not evidence: the walk keeps what it walked and stays a one-sided breakpoint (shuai 2026-10-09: 100 kb)")
    e.add_argument("--workdir", help="where the pool FASTA and index live (default: <out>.pool)")
    e.add_argument("--pool-fastq", help="raw reads of the sample (fasta/fastq, may be gzipped): the pool is ALL of them (recommended). Without it, only the BAM's unmapped reads are used")
    e.add_argument("--reuse-pool", help="workdir of a previously built pool (pool.fa) to skip rewriting the FASTA")
    e.add_argument("--low-mem", action="store_true", help="bounded-memory pool: no whole-pool index; a candidate subpool is filled by streaming pool.fa (minimap2 subprocess) at the seeds and whenever a walk stalls. Recruited reads match the whole-pool index; count-based evidence (carrier depth, high-copy brake) is approximate")
    e.add_argument("--threads", type=int, default=4)
    e.add_argument("--tip-len", type=int, default=5000, help="seed tip length used to recruit reads")
    e.add_argument("--max-hits", type=int, default=0, help="cap on reads recruited per tip per round; 0 = no cap (default)")
    e.add_argument("--legacy-pool", action="store_true", help="align every unmapped read each round (no index)")
    e.add_argument("--decoy-prefix", help="benchmark only: read-name prefix of decoy reads, to count false recruits")
    e.add_argument("--ref", help="reference fasta: stop when an extension re-enters the reference (at the partner breakpoint = done; elsewhere = flag)")
    e.add_argument("--consensus-af", type=float, default=0.30, help="round 28 (M161): a site whose frequency the pool estimates below this (carriers / (carriers + reads through the reference junction)) takes each round the overhang its other reads corroborate (extend._choose_agreeing) and has its final ALT voted by every read holding the haplotype except those placed better elsewhere in --ref (extend.polish_assembled(ref=)); a per-round vote over each appended stretch was measured and removed (no ALT closer to the truth, one farther); other sites are walked as before; 0 disables")
    e.add_argument("--closure-reads", type=int, default=2, help="round 28: an overlap running through a brake-stopped tip is a meeting when the stopped side has at least this many host carriers at its junction and at least this many reads of this genome cross the meeting window (extend.meeting_evidence); the VCF's min_support")
    e.add_argument("--depth-ratio", type=float, default=5.0, help="stop a side when the reads matching its whole tip exceed this x the carrier depth measured in the pool (reads spanning the breakpoint junction): the tip is shared by more genomes than the carrier; 0 disables")
    e.add_argument("--fasta", help="write bridged insertion sequences")
    e.add_argument("--recruited", help="prefix for the recruited-read files (<prefix>.fa / .tsv); default <out>.recruited")
    e.add_argument("--seeds-fasta", help="big-events' --bridge-fasta: the consensus PARTIAL tails are the walks' seeds, the exported sequences the recruitment bait of exact rows (without it a row's longest own tail is its seed)")
    e.add_argument("--partner-fasta", help="alternative-contig insert FASTA written by big-events (<bridge-fasta>.partner.fa); default: the *.ins.fa.partner.fa next to the candidates table")
    e.add_argument("--extend-homolog", action="store_true", help="also extend sites whose partner contig is classified as another organism's homolog (default: stop there)")
    e.add_argument("--sample", help="name of this run's own sample (provenance of the pool's reads; default: the pool's pool.samples.tsv, else 'own')")
    e.add_argument("--pool-sources", help="cross-sample recruitment: TSV sample<TAB>fastq of OTHER samples' raw reads, screened in batches against this run's tips (+ the host contigs for the strain test: >= --strain-min-reads reads at >= 0.99 over >= 1 kb); their reads extend walks, never vote (finddel/pool.py add_sources). Needs --ref")
    e.add_argument("--foreign-hits", help="cross-sample recruitment: directory of pre-screened <sample>.fa files (bench/screen_sources.sh foreign_hits/); reads with a groups= comment are kept only for this run's contigs")
    e.add_argument("--cross-sample-iterations", type=int, default=2, help="screening passes of --pool-sources: pass 1 streams every source past the seeds' tips, each later pass past the tips of the walks that did not close, re-walking the sites that gained a read; stops early when no source adds a read")
    e.add_argument("--cross-sample-targets", help="write this run's pass-1 cross-sample screening targets (host contigs + the seeds' tips + exact inserts, finddel.pool target naming) to this FASTA and stop before any walk: the input of bench/screen_sources.sh for a batch screen (--foreign-hits)")
    e.add_argument("--strain-min-reads", type=int, default=50, help="--pool-sources: reads a source must place on a host contig at >= 0.99 over >= 1 kb to count as carrying its strain (else its tip hits are another strain's, discarded)")
    e.add_argument("-o", "--out", required=True)
    e.set_defaults(func=cmd_extend)


    rf = sub.add_parser("refine", help="re-align one supporting read per breakpoint: drop repeat-caused calls, pin exact boundaries")
    rf.add_argument("table", help="candidate TSV (big-events / extended / final)")
    rf.add_argument("--bam", required=True, help="BAM with the read sequences (finddel map output)")
    rf.add_argument("--ref", required=True)
    rf.add_argument("--threads", type=int, default=1)
    rf.add_argument("--anchor-len", type=int, default=2000, help="read bases adjacent to the junction used as anchor")
    rf.add_argument("--min-anchor", type=int, default=500, help="shorter anchors give no verdict (short_anchor)")
    rf.add_argument("--repeat-margin", type=float, default=None, help="(default: the platform profile's, hifi 0.005) second locus within this identity of the first = repeat")
    rf.add_argument("--max-reads", type=int, default=3, help="reads tried per junction before the repeat verdict")
    rf.add_argument("--max-shift", type=int, default=50, help="max refined-vs-reported shift accepted (bp)")
    rf.add_argument("--min-identity", type=float, default=None, help="(default: the platform profile's, hifi 0.995) analysis identity cutoff for the reads used")
    rf.add_argument("--ins-fasta", action="append", help="exported insertion FASTA(s) (ins.fa, extended.fa): the junction graph builds INS / REP walks from them; repeatable")
    rf.add_argument("--min-support", type=int, default=2, help="reads a walk of the junction graph needs to stand (finddel/graph.py; big-events / vcf use the same number)")
    rf.add_argument("--pool-fastq", help="raw reads of the sample: the read pool of the linker's M145 context test (finddel/translocation.py); indexed into --workdir")
    rf.add_argument("--reuse-pool", help="workdir of a previously built pool (<dir>/pool.fa) instead of --pool-fastq")
    rf.add_argument("--workdir", help="where the pool FASTA and index live (default: <out>.pool)")
    rf.add_argument("--low-mem", action="store_true", help="bounded-memory pool (see extend --low-mem)")
    rf.add_argument("-o", "--out", required=True)
    rf.set_defaults(func=cmd_refine)

    v = sub.add_parser("vcf", help="write resolved events (DEL, INS, REP, INV) as VCF 4.2")
    v.add_argument("table", help="candidate TSV (big-events / extended / final)")
    v.add_argument("--ref", required=True)
    v.add_argument("--ins-fasta", action="append", help="bridged / extended insertion FASTA(s) supplying ALT sequences (repeatable)")
    v.add_argument("--sample", default="SAMPLE")
    v.add_argument("--bam", help="BAM: compute spanning reads / AF for rows that lack them")
    v.add_argument("--min-support", type=int, default=2)
    v.add_argument("--baseline-identity", type=float, help="sample-wide median read identity, written to the header")
    v.add_argument("--drop-low-identity", action="store_true", help="omit records whose supporting reads are below 99.5%% identity")
    v.add_argument("--homolog-identity", type=float, default=0.95, help="FILTER PARTNER_HOMOLOG for alternative-contig calls whose partner identity around the event is below this")
    v.add_argument("--homolog-coverage", type=float, default=0.5, help="FILTER PARTNER_HOMOLOG when the partner aligns to less than this fraction of the +-20 kb window")
    v.add_argument("--depth-check-min", type=int, default=10000, help="deletions at least this long get DEPTH_RATIO (interval depth / flank depth) and EXPECTED_DEPTH_RATIO (1 - AF) as information")
    v.add_argument("--reuse-pool", help="read pool built by extend (<dir>/pool.fa): test every complete record for a circular form (INFO CIRCULAR, CIRC_*; finddel/circle.py)")
    v.add_argument("--pool-fastq", help="raw reads of the sample for the circle test, indexed into --workdir")
    v.add_argument("--low-mem", action="store_true", help="bounded-memory circle-test pool (see extend --low-mem)")
    v.add_argument("--workdir"); v.add_argument("--threads", type=int, default=4)
    v.add_argument("-o", "--out", required=True)
    v.set_defaults(func=cmd_vcf)

    ci = sub.add_parser("circle", help="add the circle test (INFO CIRCULAR, CIRC_*) to a finished Finddel VCF, from the sample's read pool")
    ci.add_argument("vcf", nargs="+", help="Finddel VCF(s) of one sample (one reference)")
    ci.add_argument("--ref", required=True, help="the reference the VCFs refer to")
    ci.add_argument("--reads", help="raw reads of the sample: only the reads mapping to the records' junction cores are kept (no whole-sample index)")
    ci.add_argument("--reuse-pool", help="read pool directory (<dir>/pool.fa + its index)")
    ci.add_argument("--pool-fastq", help="raw reads of the sample, indexed whole into --workdir")
    ci.add_argument("--low-mem", action="store_true", help="bounded-memory pool for --reuse-pool / --pool-fastq (see extend --low-mem); --reads is already low-memory by construction")
    ci.add_argument("--workdir"); ci.add_argument("--threads", type=int, default=4)
    ci.add_argument("--min-support", type=int, default=2)
    ci.add_argument("-o", "--out", help="output VCF (one input)")
    ci.add_argument("--out-dir", help="output directory, one VCF per input under its own name")
    ci.set_defaults(func=cmd_circle)

    an = sub.add_parser("annotate", help="what IS each InDel sequence: plasmid / prophage / transposon, which genes (bakta + geNomad)")
    an.add_argument("vcf", help="Finddel VCF (finddel vcf output)")
    an.add_argument("--ref", required=True, help="reference fasta the VCF refers to (source of the deleted segments)")
    an.add_argument("--workdir", help="where the FASTA and the tool outputs live (default: <out>.work)")
    an.add_argument("--genes-out", help="optional per-gene table (audit trail behind every counter)")
    an.add_argument("--threads", type=int, default=8)
    an.add_argument("--min-len", type=int, default=200, help="skip sequences shorter than this")
    an.add_argument("--include-bnd", action="store_true", help="also annotate the one-sided breakpoint tails (BND ALT)")
    an.add_argument("--bakta-bin", default=annot.BAKTA_BIN); an.add_argument("--bakta-db", default=annot.BAKTA_DB)
    an.add_argument("--genomad-bin", default=annot.GENOMAD_BIN); an.add_argument("--genomad-db", default=annot.GENOMAD_DB)
    an.add_argument("--genomad-splits", type=int, default=0, help="geNomad --splits (only needed when mmseqs2 runs out of memory)")
    an.add_argument("--skip-bakta", action="store_true", help="do not run bakta (existing output is still parsed)")
    an.add_argument("--skip-genomad", action="store_true", help="do not run geNomad (existing output is still parsed)")
    an.add_argument("--rerun-bakta", action="store_true"); an.add_argument("--rerun-genomad", action="store_true")
    an.add_argument("--skip-markers", action="store_true", help="do not search the satellite-marker HMM set (finddel/satellite.py; existing markers.domtbl is still parsed)")
    an.add_argument("--marker-hmms", default=annot.SAT.MARKER_HMMS, help="the satellite-marker HMM set (scripts/build_satellite_markers.sh)")
    an.add_argument("--marker-table", default=annot.SAT.MARKER_TABLE, help="its profile -> category table (markers.tsv)")
    an.add_argument("--rerun-markers", action="store_true")
    an.add_argument("-o", "--out", required=True, help="full annotation table; <out>.profile.tsv is written next to it")
    an.set_defaults(func=cmd_annotate)

    se = sub.add_parser("seed-extend", help="assemble the element around seeds (spacers, a marker gene, reads) from the raw reads: "
                                            "seed reads -> walks (extend's walker) -> circles, integrated forms, host sites")
    se.add_argument("--seeds", required=True, help="FASTA of seeds; a seed of 20-499 nt is searched exactly, a longer one by alignment; "
                                                   "a tandem repeat of a unit <= 6 nt names no place and is skipped")
    se.add_argument("--spacers", action="store_true", help="the seeds are CRISPR spacers: a copy inside an array (the bases beside it recur "
                                                            "within 150 nt) is the spacer itself, not its target, and is ignored")
    se.add_argument("--seed-groups", help="TSV seed<TAB>group: seeds expected on one element (the spacers of one genome); orders the walks")
    se.add_argument("--pool-fastq", help="ALL raw reads of the sample (indexed into --workdir)")
    se.add_argument("--reuse-pool", help="read pool directory (<dir>/pool.fa + its index)")
    se.add_argument("--workdir", help="pool directory for --pool-fastq (default: <out>.pool)")
    se.add_argument("--end-trim", default="auto", help="bases cut from both read ends when the pool is built: 'auto' (a primer shared by "
                                                       "> 30 %% of the read ends = an amplified library; its length + 4) or a number")
    se.add_argument("--ref", help="the sample's assembly (recommended) or the host genomes: seeds a contig holds are not walked, "
                                  "a walk stops where it arrives in a contig longer than --max-len")
    se.add_argument("--vcf", nargs="*", help="Finddel VCFs on contigs of --ref: a seed inside a record is that record's element")
    se.add_argument("--close-contigs", action="store_true", help="a LINEAR contig within --max-len that holds seeds is a fragment: walk it from its two ends (closes or extends it); "
                                                                  "by default it is reported as the contig and not extended")
    se.add_argument("--min-identity", type=float, default=0.98, help="identity a read needs on the walk and on the element (0.98 = `finddel map`'s; "
                                                                  "hotspring_1, an amplified library: 708 seed reads at low depth at 0.99, 65 at 0.98)")
    se.add_argument("--max-len", type=int, default=200000, help="walk budget; also the longest contig that can be an element")
    se.add_argument("--min-support", type=int, default=2)
    se.add_argument("--annotate", action="store_true", help="classify the elements and bound unresolved host sites (bakta + geNomad, as `finddel annotate`)")
    se.add_argument("--bakta-bin", default=annot.BAKTA_BIN); se.add_argument("--bakta-db", default=annot.BAKTA_DB)
    se.add_argument("--genomad-bin", default=annot.GENOMAD_BIN); se.add_argument("--genomad-db", default=annot.GENOMAD_DB)
    se.add_argument("--threads", type=int, default=4)
    se.add_argument("-o", "--out", required=True, help="output prefix: .elements.fa/.tsv .forms.fa .junctions.tsv .sites.tsv .seeds.tsv .seed_reads.tsv .recruited.fa/.tsv .run.tsv")
    se.set_defaults(func=cmd_seed_extend)

    cr = sub.add_parser("crispr", help="CRISPR spacers as seeds: arrays (minced), the new spacers of the reads, the InDel records that hold "
                                       "them, and the elements the spacers come from (seed-extend), with spacer x element tables")
    cr.add_argument("--manifest", help="TSV with header genome, fa, bam, vcf: the genomes of ONE sample (one read pool)")
    cr.add_argument("--ref", help="one genome (FASTA of its contigs)"); cr.add_argument("--genome", help="its name (default: the file name)")
    cr.add_argument("--bam", help="all reads of the sample on that genome (`finddel map`): the source of the new spacers")
    cr.add_argument("--vcf", help="its Finddel VCF: the records that hold new spacers, and the elements seeds inside records belong to")
    cr.add_argument("--assembly", help="the sample's whole assembly: spacers a contig holds are not walked (default: the genomes)")
    cr.add_argument("--seeds", choices=("new", "all"), default="new", help="which spacers are searched and walked: the new ones (default) or all; every spacer is placed on what is found")
    cr.add_argument("--minced-bin", default="/shared/software/bin/minced")
    cr.add_argument("--pool-fastq", help="ALL raw reads of the sample (indexed into --workdir)")
    cr.add_argument("--reuse-pool", help="read pool directory (<dir>/pool.fa + its index)")
    cr.add_argument("--workdir", help="pool directory for --pool-fastq (default: <out>.pool)")
    cr.add_argument("--end-trim", default="auto", help="as seed-extend")
    cr.add_argument("--min-identity", type=float, default=0.98); cr.add_argument("--max-len", type=int, default=200000)
    cr.add_argument("--min-support", type=int, default=2)
    cr.add_argument("--annotate", action="store_true", help="classify the elements and bound unresolved host sites (bakta + geNomad)")
    cr.add_argument("--bakta-bin", default=annot.BAKTA_BIN); cr.add_argument("--bakta-db", default=annot.BAKTA_DB)
    cr.add_argument("--genomad-bin", default=annot.GENOMAD_BIN); cr.add_argument("--genomad-db", default=annot.GENOMAD_DB)
    cr.add_argument("--threads", type=int, default=4)
    cr.add_argument("-o", "--out", required=True, help="output prefix: .arrays.tsv .spacers.tsv .targets.tsv .host_element.tsv + the seed-extend files")
    cr.set_defaults(func=cmd_crispr)

    rp = sub.add_parser("repeats", help="repeat features of one contig (Red on the contig alone, copies / tandem / inverted by self-alignment): a table for the reader, nothing downstream reads it")
    rp.add_argument("ref", help="reference fasta (the contig is extracted from it)")
    rp.add_argument("--contig", help="the contig to annotate"); rp.add_argument("--contigs", help="file with one contig per line (one Red run each, one merged table)")
    rp.add_argument("--workdir", help="where the contig FASTA and Red's output live (default: <out>.red)")
    rp.add_argument("--threads", type=int, default=4); rp.add_argument("--red-bin", default="Red")
    rp.add_argument("--no-classify", action="store_true", help="write Red's intervals only (no copies / kind / family)")
    rp.add_argument("-o", "--out", required=True, help="repeats.tsv: contig start end length kind family unit copies divergence strand note (1-based closed)")
    rp.set_defaults(func=cmd_repeats)

    td = sub.add_parser("tandem", help="tandem repeats of a contig by Tandem Repeats Finder 4.09 (units 2-2000 bp, TRF's ceiling; harmonics dropped, each array's higher-order repeat in the note column). `finddel refine` uses the same TRF table per row (column tandem_repeat -> INFO TANDEM_REPEAT); this table is for the reader / benchmarks")
    td.add_argument("ref", help="reference fasta")
    td.add_argument("--contig", help="one contig"); td.add_argument("--contigs", help="file with one contig per line (default: every contig)")
    td.add_argument("--min-unit", type=int, default=2); td.add_argument("--max-unit", type=int, default=2000, help="<= 2000 (TRF MaxPeriod ceiling)")
    td.add_argument("--min-copies", type=int, default=3)
    td.add_argument("-o", "--out", required=True, help="tandem.tsv: add_repeats.py's columns, kind=tandem, divergence = 1 - TRF percent matches; or *.gff3")
    td.set_defaults(func=cmd_tandem)

    m = sub.add_parser("map", help="minimap2 (--secondary=no) of ALL reads of the metagenome against ONE genome (--ref = its contigs), "
                                   "identity-filtered sorted BAM (non-competitive single-genome mapping, the only mapping Finddel supports)")
    m.add_argument("--ref", required=True, help="the genome to analyse: a FASTA of its contigs (the same --ref every later stage takes)")
    m.add_argument("--reads", required=True); m.add_argument("-o", "--out", required=True)
    m.add_argument("--threads", type=int, default=8); m.add_argument("--min-identity", type=float, default=None, help="(default: the platform profile's, hifi 0.98)")
    m.add_argument("--preset", default=None, help="minimap2 preset (default: the platform profile's, hifi map-hifi)"); m.add_argument("--extra", help="extra minimap2 options")
    m.set_defaults(func=cmd_map)
    mf = sub.add_parser("map-filter", help="(internal) SAM on stdin -> identity-filtered BAM on stdout")
    mf.add_argument("--min-identity", type=float, default=None, help="(default: the platform profile's, hifi 0.98)")
    mf.set_defaults(func=cmd_map_filter)

    # the platform profile (finddel/platform.py): every command that maps reads, builds an aligner or has a default
    # that belongs to the platform takes --platform; without it the FINDDEL_PLATFORM environment variable, else hifi
    for name in PLATFORM_COMMANDS:
        sub.choices[name].add_argument("--platform", choices=sorted(platform.PROFILES), default=None,
                                       help="sequencing platform profile (default: $FINDDEL_PLATFORM, else hifi)")
    return p


# the commands that take --platform (every one that reaches a read-preset aligner or a platform default), and the
# option -> Profile field of each default that the profile supplies (argparse default None = not given)
PLATFORM_COMMANDS = ("run", "map", "map-filter", "signals", "big-events", "extend", "refine", "vcf", "circle",
                     "seed-extend", "crispr")
PROFILE_DEFAULTS = {
    "run": {"min_identity": "map_identity", "analysis_identity": "analysis_identity"},
    "map": {"min_identity": "map_identity", "preset": "map_preset"},
    "map-filter": {"min_identity": "map_identity"},
    "signals": {"min_identity": "analysis_identity"},
    "big-events": {"allele_identity": "allele_identity"},
    "extend": {"min_identity": "recruit_identity"},
    "refine": {"min_identity": "analysis_identity", "repeat_margin": "repeat_margin"},
}


def _apply_profile_defaults(a: argparse.Namespace) -> argparse.Namespace:
    """Set the active platform profile (--platform, else the environment, else hifi) and fill every option of the
    command that was not given from it. An explicit option always wins."""
    if getattr(a, "platform", None):
        platform.set_active(a.platform)
    prof = platform.active()
    for opt, field in PROFILE_DEFAULTS.get(a.cmd, {}).items():
        if getattr(a, opt) is None:
            setattr(a, opt, getattr(prof, field))
    return a


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)     # the profile and its defaults are applied by the parser
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
