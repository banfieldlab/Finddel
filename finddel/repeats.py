"""Repeat annotation of ONE contig with Red (REpeat Detector), classified by self-alignment: a table, not a verdict.

`finddel repeats <ref.fa> --contig X -o X.repeats.tsv` is the first stage of the per-genome pipeline
(bench/run_contig.sh). It writes the contig's repeat features and NOTHING downstream reads the table (decision
2026-09-23): signals / big-events / extend / refine keep their own on-line repeat tests (RefIndex._block_is_repeat,
seq_is_repeat, refine's anchor verdict, normalize's period test). The table is for the reader and for the audit
(bench/evaluate.py `in_repeat` reads the same columns from the simulation truth tables of bench/add_repeats.py).

Red (Girgis 2015) is de novo: it counts k-mers of its input, trains an HMM on them and reports the intervals it
scores as repetitive, of every class (interspersed, tandem, inverted), without classifying them or counting
copies. It runs on the contig alone (Finddel processes one genome at a time), so its training set is the contig:
on a short contig (tens of kb) the statistics are thin and a 2-copy repeat may score weakly; a repeat below the
k-mer resolution (a few tens of bp) is not seen, which is below Finddel's 50 bp event floor anyway. Red's output is
0-based half-open (`-frm 2`); it becomes 1-based closed once, in `parse_red`, like every Finddel coordinate.

Classification (`classify`, default on) maps each Red interval of >= MIN_CLASSIFY bp against the contig with
mappy, all chains, both strands, and counts the hits other than the interval itself that cover >= COVER of it at
identity >= MIN_IDENTITY: `copies` = 1 + that number (copies on THIS contig only). A same-strand copy overlapping
the interval itself is a tandem array (`unit` = the offset between the two placements); a minus-strand copy makes
the feature `inverted`; two or more copies with neither is `interspersed`; a single copy on the contig stays
`repeat` (Red saw its k-mers repeated: short internal repeats, or copies on other contigs, cf. FP_CATALOG M11).
`family` unites features whose copies land on each other (>= COVER of the shorter), union-find like
candidates.merge_placements. `divergence` is 1 - the lowest identity over the copies (the most diverged one; for
a tandem array the identity between units).
"""
from __future__ import annotations

import bisect
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

COLUMNS = ["contig", "start", "end", "length", "kind", "family", "unit", "copies", "divergence", "strand", "note"]
MIN_CLASSIFY = 100      # a Red interval shorter than this is written as `repeat` without a self-alignment
MIN_IDENTITY = 0.95     # a hit at or above this identity is a copy (RefIndex._block_is_repeat's bar)
COVER = 0.8             # ... when it covers this fraction of the interval
MM_F_ALL_CHAINS = 0x800000


class RedFailed(RuntimeError):
    pass


def extract_contig(ref_fa: str, contig: str, out_dir: str) -> str:
    """Write <out_dir>/<contig>.fa (Red reads a DIRECTORY of .fa files) and return its path."""
    import pysam
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{contig}.fa")
    with pysam.FastaFile(ref_fa) as fa:
        if contig not in fa.references:
            raise SystemExit(f"[finddel repeats] contig {contig} is not in {ref_fa}")
        seq = fa.fetch(contig)
    with open(path, "w") as fh:
        fh.write(f">{contig}\n")
        for i in range(0, len(seq), 80):
            fh.write(seq[i:i + 80] + "\n")
    return path


def run_red(genome_dir: str, rpt_dir: str, threads: int = 4, red_bin: str = "Red", log=None) -> str:
    """Run Red on every .fa in genome_dir (one contig here) and return the repeats file of the first one.
    No timeout: SLURM owns the walltime (CLAUDE.md)."""
    if shutil.which(red_bin) is None:
        raise SystemExit(f"[finddel repeats] {red_bin} not found: conda install -n finddel -c bioconda red")
    os.makedirs(rpt_dir, exist_ok=True)
    cmd = [red_bin, "-gnm", genome_dir, "-rpt", rpt_dir, "-frm", "2", "-cor", str(max(1, threads))]
    if log:
        log(" ".join(cmd))
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if res.returncode != 0:
        # Red trains an HMM on its input; on a contig with (almost) no repeated k-mers the training has no
        # non-repeat state ("The number of states must be positive", seen on a 59 kb susan contig) and Red aborts.
        # That is the tool's answer for this contig, reported as such: the caller writes an empty table.
        raise RedFailed(f"Red exited {res.returncode}: " + " | ".join(
            l.strip() for l in res.stdout.strip().splitlines()[-3:]))
    # `-frm 2` names the file .bed, `-frm 1` .rpt
    rpts = sorted(f for f in os.listdir(rpt_dir) if f.endswith((".rpt", ".bed")))
    if not rpts:
        raise SystemExit(f"[finddel repeats] Red wrote no .rpt / .bed into {rpt_dir}:\n{res.stdout[-2000:]}")
    return os.path.join(rpt_dir, rpts[0])


def parse_red(rpt: str) -> pd.DataFrame:
    """Red `-frm 2` lines `name<TAB>start<TAB>end`, 0-based half-open -> 1-based closed, once, here."""
    rows = []
    with open(rpt) as fh:
        for line in fh:
            p = line.split()
            if len(p) < 3 or p[0].startswith("#"):
                continue
            s0, e0 = int(p[1]), int(p[2])
            if e0 <= s0:
                continue
            rows.append(dict(contig=p[0], start=s0 + 1, end=e0, length=e0 - s0, kind="repeat", family="",
                             unit="", copies="", divergence="", strand="", note=""))
    return pd.DataFrame(rows, columns=COLUMNS)


@dataclass
class _Copy:
    start: int      # 1-based closed, on the contig
    end: int
    strand: int     # +1 / -1
    identity: float


@dataclass
class _Feat:
    start: int
    end: int
    copies: list = field(default_factory=list)   # placements elsewhere on the contig (>= COVER of the feature)
    unit: int = 0                                # tandem: the smallest shift at which the feature matches itself
    unit_id: float = 0.0                         # identity of that shifted self-hit (divergence between units)

    @property
    def length(self):
        return self.end - self.start + 1


def _self_hits(al, seq: str, start: int, end: int) -> tuple[list[_Copy], int, float]:
    """Placements of contig[start..end] on the contig (mappy all chains, both strands).
    Returns (copies elsewhere, tandem unit, tandem identity). A + strand hit lying on the feature itself SHIFTED
    by d bases (r_st - q_st != start) over at least half the feature is the array matching itself one or more
    units along, and the smallest such |d| is the unit; no identity bar applies to it (the hit is the feature
    against itself, so its identity IS the divergence between units: with one, a 3 %-diverged array lost its
    unit or reported a harmonic, code review 2026-09-23). A hit overlapping the feature on the minus strand is
    the feature's own palindromic part, not a copy, and is skipped. A hit away from the feature covering
    >= COVER of it at identity >= MIN_IDENTITY is a copy."""
    q = seq[start - 1:end]
    n = len(q)
    copies, cover, ident_at = [], {}, {}
    for h in al.map(q):
        ident = h.mlen / h.blen if h.blen else 0.0
        r_st, r_en = h.r_st + 1, h.r_en          # 1-based closed
        if _overlap(r_st, r_en, start, end) > 0:
            if h.strand > 0:
                d = abs((r_st - h.q_st) - start)
                if d:
                    # a diverged array aligns to itself in several chains at one shift: their coverage adds up
                    # (a 1 kb x 4 array at 3 % divergence has no single chain over half the feature)
                    key = min((k for k in cover if abs(k - d) <= 3), default=d)
                    cover[key] = cover.get(key, 0) + (h.q_en - h.q_st)
                    ident_at[key] = max(ident_at.get(key, 0.0), ident)
            continue
        if ident >= MIN_IDENTITY and (h.q_en - h.q_st) >= COVER * n:
            copies.append(_Copy(r_st, r_en, 1 if h.strand > 0 else -1, ident))
    shifts = {d: ident_at[d] for d, c in cover.items() if c >= 0.5 * n}
    if not shifts:
        return copies, 0, 0.0
    unit = _refine_unit(q, shifts)
    unit_id = shifts[min(shifts, key=lambda d: (abs(d - round(d / unit) * unit), d))]
    return copies, unit, unit_id


def _kmer_codes(q: str, k: int):
    import numpy as np
    code = np.frombuffer(q.upper().encode(), dtype=np.uint8)
    lut = np.full(256, 4, dtype=np.int64)
    for i, b in enumerate(b"ACGT"):
        lut[b] = i
    c = lut[code]
    n = len(c) - k + 1
    if n <= 0:
        return None
    h = np.zeros(n, dtype=np.int64)
    bad = np.zeros(n, dtype=bool)
    for j in range(k):
        h = h * 5 + c[j:j + n]
        bad |= c[j:j + n] == 4
    h[bad] = -1
    return h


def _refine_unit(q: str, shifts: dict, k: int = 12, window: int = 4) -> int:
    """The unit of a tandem array from the shifts at which mappy aligned it to itself.

    A diverged array aligns to itself at every multiple of the unit, and the chain over ONE unit is the most
    fragmented, so the smallest mapped shift is often a harmonic (a 150 bp array at 1 % divergence: 298 bp).
    The unit is decided by k-mer autocorrelation instead: score(d) = the fraction of k-mers of the feature that
    recur d (+- window, for the indel drift within one unit) bases later. Candidates are the mapped shifts
    divided by 1..6 (+- 3 bp); the answer is, within the smallest run of neighbouring candidates scoring at
    least 0.6 of the best, the one whose exact (window 0) autocorrelation is highest."""
    import numpy as np
    h = _kmer_codes(q, k)
    n = len(q)
    if h is None:
        return min(shifts)
    cands = set()
    for d in shifts:
        for m in range(1, 7):
            base = round(d / m)
            for r in range(-3, 4):
                c = base + r
                if 20 <= c <= n // 2:
                    cands.add(c)
    if not cands:
        return min(shifts)
    scores, exact = {}, {}
    for d in sorted(cands):
        m = n - k + 1 - d - window
        if m < 50:
            continue
        hit = np.zeros(m, dtype=bool)
        a = h[:m]
        for off in range(-window, window + 1):
            j = d + off
            if j <= 0:
                continue
            eq = (a == h[j:j + m]) & (a >= 0)
            hit |= eq
            if off == 0:
                exact[d] = float(eq.mean())
        scores[d] = float(hit.mean())
    if not scores:
        return min(shifts)
    best = max(scores.values())
    if best < 0.2:
        return min(shifts)
    good = sorted(d for d, sc in scores.items() if sc >= 0.6 * best)
    run = [good[0]]
    for d in good[1:]:
        if d - run[-1] > 1:
            break
        run.append(d)
    return max(run, key=lambda d: exact.get(d, 0.0))


def _overlap(a_st, a_en, b_st, b_en) -> int:
    return max(0, min(a_en, b_en) - max(a_st, b_st) + 1)


def classify(df: pd.DataFrame, seq: str, min_len: int = MIN_CLASSIFY) -> pd.DataFrame:
    """Fill kind / copies / unit / strand / family / divergence of a parse_red table from a self-alignment of
    each interval against the contig sequence `seq`. Returns a new table with the same columns.
    kind: tandem (the feature matches itself shifted by `unit`; copies = length / unit), inverted (exactly one
    other copy, on the minus strand: an inverted pair), interspersed (>= 2 copies on the contig; `strand` lists
    the orientations of the others), repeat (a single copy on this contig)."""
    import mappy
    if not len(df):
        return df.copy()
    al = mappy.Aligner(seq=seq, preset="asm20", extra_flags=MM_F_ALL_CHAINS, best_n=500)
    feats: list[_Feat] = []
    for r in df.itertuples(index=False):
        f = _Feat(int(r.start), int(r.end))
        if f.length >= min_len:
            f.copies, f.unit, f.unit_id = _self_hits(al, seq, f.start, f.end)
        feats.append(f)
    # union-find over features whose copies land on each other. Precondition of the window walk below: the
    # features are pairwise disjoint (Red's segmentation of one contig is), so sorted by start they are sorted
    # by end too and the walk back over predecessors may stop at the first one ending before the copy.
    parent = list(range(len(feats)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(feats)), key=lambda i: feats[i].start)
    starts = [feats[i].start for i in order]
    for i, f in enumerate(feats):
        for c in f.copies:
            # every feature j overlapping the copy by >= COVER of the shorter joins i: from the first feature
            # starting at or after the copy, walking back over those that start before it and reach into it
            j0 = bisect.bisect_left(starts, c.start)
            while j0 > 0 and feats[order[j0 - 1]].end >= c.start:
                j0 -= 1
            for jj in range(j0, len(order)):
                j = order[jj]
                if feats[j].start > c.end:
                    break
                if j == i:
                    continue
                ov = _overlap(feats[j].start, feats[j].end, c.start, c.end)
                short = min(feats[j].length, c.end - c.start + 1)
                if ov >= COVER * short:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri
    fam_id: dict = {}
    out = df.copy()
    cols = {k: [] for k in ("kind", "family", "unit", "copies", "divergence", "strand", "note")}
    for i, f in enumerate(feats):
        if f.length < min_len:
            for k in cols:
                cols[k].append("")
            cols["kind"][-1] = "repeat"; cols["note"][-1] = "below_classify_length"
            continue
        n_copies = 1 + len(f.copies)
        minus = [c for c in f.copies if c.strand < 0]
        plus = [c for c in f.copies if c.strand > 0]
        if f.unit:
            kind, copies, unit = "tandem", max(2, round(f.length / f.unit)), f.unit
        elif n_copies == 2 and minus:
            kind, copies, unit = "inverted", 2, ""
        elif n_copies >= 2:
            kind, copies, unit = "interspersed", n_copies, ""
        else:
            kind, copies, unit = "repeat", 1, ""
        root = find(i)
        if (f.copies or f.unit) and root not in fam_id:
            fam_id[root] = f"F{len(fam_id) + 1}"
        # divergence = 1 - the LOWEST identity: the most diverged copy (tandem: between the units)
        ids = [c.identity for c in f.copies] + ([f.unit_id] if f.unit else [])
        div = f"{1.0 - min(ids):.4f}" if ids else ""
        strand = ("+" if plus else "") + ("-" if minus else "")
        cols["kind"].append(kind); cols["family"].append(fam_id.get(root, "")); cols["unit"].append(unit)
        cols["copies"].append(copies); cols["divergence"].append(div); cols["strand"].append(strand)
        note = "no_copy_on_contig" if kind == "repeat" else ""
        if kind == "tandem" and f.copies:
            note = f"array_copies_elsewhere={len(f.copies)}"
        cols["note"].append(note)
    for k, v in cols.items():
        out[k] = v
    return out


def write_table(df: pd.DataFrame, path: str) -> None:
    df = df[COLUMNS].sort_values(["contig", "start", "end"])
    df.to_csv(path, sep="\t", index=False)


def annotate_contig(ref_fa: str, contig: str, out_tsv: str, workdir: Optional[str] = None, threads: int = 4,
                    do_classify: bool = True, red_bin: str = "Red", log=None) -> pd.DataFrame:
    """The whole stage for one contig: extract -> Red -> parse -> classify -> write. Returns the table."""
    workdir = workdir or (out_tsv + ".red")
    gdir = os.path.join(workdir, "genome")
    contig_fa = extract_contig(ref_fa, contig, gdir)
    try:
        rpt = run_red(gdir, os.path.join(workdir, "rpt"), threads=threads, red_bin=red_bin, log=log)
    except RedFailed as e:
        if log:
            log(f"{contig}: {e}; writing an empty table")
        write_table(pd.DataFrame(columns=COLUMNS), out_tsv)
        return pd.DataFrame(columns=COLUMNS)
    df = parse_red(rpt)
    if do_classify:
        with open(contig_fa) as fh:
            seq = "".join(l.strip() for l in fh if not l.startswith(">"))
        df = classify(df, seq)
    write_table(df, out_tsv)
    if log:
        n = len(df)
        bp = int(df["length"].sum()) if n else 0
        kinds = df["kind"].value_counts().to_dict() if n else {}
        log(f"{contig}: {n} repeat features, {bp} bp ({bp / max(1, len(seq) if do_classify else 1):.3f} of the contig)"
            if do_classify else f"{contig}: {n} repeat features, {bp} bp")
        if kinds:
            log("  " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    return df


class RepeatTable:
    """Lookups on a written repeats.tsv for bench scripts (1-based closed, like the table)."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self._by: dict = {}
        for c, g in df.groupby("contig"):
            g = g.sort_values("start")
            self._by[c] = (g["start"].tolist(), g["end"].tolist(), g.to_dict("records"))

    @classmethod
    def load(cls, path: str) -> "RepeatTable":
        return cls(pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False).astype({"start": int, "end": int}))

    def overlap(self, contig: str, start: int, end: int) -> list[dict]:
        if contig not in self._by:
            return []
        starts, ends, rows = self._by[contig]
        k = bisect.bisect_right(starts, end)
        return [rows[i] for i in range(k) if ends[i] >= start]

    def at(self, contig: str, pos: int) -> list[dict]:
        return self.overlap(contig, pos, pos)


def main_cli(a) -> int:
    log = lambda m: print(f"[finddel repeats] {m}", file=sys.stderr)
    contigs = [a.contig] if a.contig else []
    if a.contigs:
        with open(a.contigs) as fh:
            contigs += [l.strip() for l in fh if l.strip()]
    if not contigs:
        raise SystemExit("[finddel repeats] give --contig or --contigs")
    frames = []
    for c in contigs:
        out = a.out if len(contigs) == 1 else f"{a.out}.{c}.tsv"
        wd = a.workdir if (a.workdir and len(contigs) == 1) else (os.path.join(a.workdir, c) if a.workdir else None)
        frames.append(annotate_contig(a.ref, c, out, workdir=wd, threads=a.threads, do_classify=not a.no_classify,
                                      red_bin=a.red_bin, log=log))
    if len(contigs) > 1:
        write_table(pd.concat(frames, ignore_index=True), a.out)
        log(f"wrote {a.out} ({sum(len(f) for f in frames)} features on {len(contigs)} contigs)")
    else:
        log(f"wrote {a.out}")
    return 0
