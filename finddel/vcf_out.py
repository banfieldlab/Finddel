"""Write Finddel calls as a standard VCF 4.2.

Input: a candidate table (big-events / extended / final TSV, 1-based coordinates) and the reference FASTA.
Only resolved events are written: DEL, INS, REP, INV. One-sided breakpoints, cross-contig links, inversion
junctions and repeat-flanked inversions stay in the TSV (shuai, 2026-09-15). INS / REP records carry the
inserted sequence in ALT when it is available (bridged / extended / alternative-contig FASTA), otherwise a
symbolic allele with SVLEN (a lower bound is flagged). Finddel coordinates already match VCF POS:
DEL / REP / INV rows give the first and last affected base, INS rows the base before the insertion.
"""
from __future__ import annotations

import math
import os
import statistics
import re
import sys
from typing import Optional

import pandas as pd
import pysam

from . import naming
from . import platform

VCF_TYPES = {"CLIP_R_ONLY": "BND", "CLIP_L_ONLY": "BND",
             "BIG_CIGAR_DEL": "DEL", "BIG_SPLIT_DEL": "DEL", "DEL": "DEL", "INS": "INS", "INS_PAIR": "INS",
             "REP": "REP", "REP_PAIR": "REP", "INV": "INV", "DUP": "DUP"}
MAX_SEQ = 100000  # longer alleles become symbolic
RC = str.maketrans("ACGTacgt", "TGCAtgca")
# M13 (round 22): every refine verdict's disposition is explicit. Dropped rows stay in the TSV with their verdict;
# `inconsistent` prints with FILTER REFINE_INCONSISTENT; the printed set passes; anything else - a verdict a newer
# refine writes that this exporter has never heard - prints with FILTER REFINE_UNKNOWN and a warning.
_REFINE_DROPPED = frozenset({"repeat", "mixed", "shared_segment", "partial_operations",
                             "graph_unsupported", "graph_duplicate",
                             "explained"})     # `explained`: refined tables written before the junction graph (2026-10-05)
_REFINE_PRINTED = frozenset({"unique", "not_applicable", "no_read", "one_sided", "short_anchor", "inconsistent", "host_segment", "", "nan"})


def _f(v, nd=3):
    try:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return round(float(v), nd)
    except (TypeError, ValueError):
        return None


def _seqs_from_fasta(paths) -> tuple[dict, dict, dict]:
    """Bridged / extended / alternative-contig insertion FASTAs: header '>contig:start-end ...' -> list of
    (start, sequence) per contig, plus every non-partner sequence keyed by its identity (`_seq_id`), which a row's
    `alt_seq` column points at (M07). Rows without that pointer are matched by position (+- 1 kb) and length
    (+- 2%), because the header coordinates come from the row as it was when the sequence was assembled (before
    merging / re-coordinating)."""
    partial = {}  # contig -> [(start, side, len)] for PARTIAL records (never used as ALT)
    out = {}
    by_hash = {}
    for p in paths or []:
        try:
            fa = pysam.FastxFile(p)
        except (OSError, ValueError):
            continue
        for rec in fa:
            key = rec.name.split()[0]
            if ":" not in key:
                continue
            c, rng = key.rsplit(":", 1); s = rng.split("-")[0]
            try:
                s = int(s)
            except ValueError:
                continue
            comment = rec.comment or ""
            if "REFUSED" in comment:
                continue        # a re-entry closure the other side contradicted (round 14): kept for review, never an ALT
            if "PARTIAL" in comment:
                side = "R" if "side=R" in comment else "L"
                allele = int(comment.split("allele=")[1].split("/")[0]) if "allele=" in comment else 1
                rid = comment.split(" read=")[1].split()[0] if " read=" in comment else ""
                partial.setdefault(c, []).append((s, side, allele, rec.sequence, rid))
            else:
                out.setdefault(c, []).append((s, rec.sequence, "by=alt_contig" in comment))
                if "by=alt_contig" not in comment:
                    by_hash[_seq_id(rec.sequence)] = rec.sequence
    return out, partial, by_hash


def owned_partials(partial: dict, contig: str, positions, reads, tol: int = 50, cap: int = 50) -> list:
    """The PARTIAL records at `positions` (within `tol`) that belong to a row with read names `reads`: a record is the
    row's when the read it names is one of the row's. Several rows share a site (two alleles of one junction, a pair
    row beside the closure of another allele), and a tail picked by position alone hands one row another's sequence:
    543_C 1773313, a 2-read pair whose own tails dissolved into reference flank took the 23-read allele's 6.6 / 6.0 kb
    seeds, the junction graph fitted that allele's reads to it, and the closed 12,280 bp insertion became its duplicate.
    By position alone only when ownership cannot be told: no record names a read, or the row's name list is capped."""
    recs = [x for x in partial.get(contig, []) if any(abs(x[0] - p) <= tol for p in positions)]
    names = set(reads or [])
    if not recs or not names:
        return recs
    if any(x[4] for x in recs) and len(names) < cap:
        return [x for x in recs if not x[4] or x[4] in names]
    return recs


def own_tails(partial: dict, row, side: str) -> list:
    """The known tail of a one-sided row (CLIP_R_ONLY / CLIP_L_ONLY): what its own reads wrote, never a record that
    merely lies at its position. refine's one-sided rewrite carries the tail in `refine_tail`; every other producer
    (haplotype.rows_from_path, molecules, cmd_extend's split of a pair no walk joined) writes it as `size` and as ONE
    PARTIAL record at the row's junction - the junction refine keeps in `orig_start` when it moves the row - named by
    one of the row's reads (F8, 8780709). Of the records there that the row's reads wrote (owned_partials, 251238a),
    the row's tail is the one of its known length: two rows at one junction can hold the same reads (circle_s3 725619,
    two alleles of one clip pile built from shared reads). `size` 0 = the row has no tail of its own (its clipped
    bases are reference flank, cmd_extend), whatever records its site holds. Picked by position (the closest PARTIAL
    within 1 kb, the last written at that distance), a row printed another's: prophage_s3 539566 (8780709's run), a
    split-back side with no tail, printed its pair's untrimmed 3,369 bp seed (reference sequence) beside the DEL it
    duplicates; circle_s3 725618 (2,352 bp known tail) a 1-read row's 4,230 bp tail; 543_C 1861968 (924 bp) another
    row's 186 bp."""
    rt = row.get("refine_tail")
    if isinstance(rt, str) and rt and rt != "nan":
        return [rt]
    size = int(row["size"]) if pd.notna(row.get("size")) else 0
    if size <= 0:
        return []
    pos = {int(row["start"])}
    o = pd.to_numeric(row.get("orig_start"), errors="coerce")
    if pd.notna(o):
        pos.add(int(o))
    reads = [x for x in str(row.get("reads", "")).split(",") if x and x != "nan"]
    recs = owned_partials(partial, str(row["contig"]), sorted(pos), reads, tol=0)
    return list(dict.fromkeys(x[3] for x in recs if x[1] == side and len(x[3]) == size))


def _partial_seqs(partial: dict, contig: str, start: int, tol: int = 1000):
    """Known partial sequences of an unresolved insertion / breakpoint at start: per side the list of sequences,
    one per allele (longest tail of each allele cluster), taken from the closest PARTIAL position."""
    res = {}
    for s, side, allele, seq, _rid in partial.get(contig, []):
        d = abs(s - start)
        if d > tol:
            continue
        if side not in res or d < res[side][0]:
            res[side] = (d, {})
        if d == res[side][0]:
            res[side][1][allele] = seq
    return [v for _, v in sorted(res.get("R", (0, {}))[1].items())], [v for _, v in sorted(res.get("L", (0, {}))[1].items())]


def _partial_lens(partial: dict, contig: str, start: int, tol: int = 1000):
    pr, pl = _partial_seqs(partial, contig, start, tol)
    return [len(x) for x in pr], [len(x) for x in pl]


def _seq_id(seq: str) -> str:
    """The identity of an exported sequence: what a row's `alt_seq` column points at (M07). Computed from the
    sequence itself, so old FASTAs need no new header field and a row keeps its pointer through every later
    re-coordination or merge."""
    import hashlib
    return hashlib.sha1(seq.upper().encode()).hexdigest()[:16]


def _alt_id(row) -> str:
    """The row's `alt_seq` pointer, or '' when the column is absent / empty (a table written before M07)."""
    try:
        v = row.get("alt_seq")
    except AttributeError:
        return ""
    return v if isinstance(v, str) and v and v != "nan" else ""


def _rotate_for_shift(fa, contig: str, r, pos: int, seq: str) -> str:
    """The inserted bases as they read at the written POS. refine's M68 (canonical_insertions) writes an insertion
    left of the reads' placement over reference the insert itself covers, and keeps the ALT the reads' own bases:
    for an approximate array copy there is no rotation that every read carries. When the reference between the
    written POS and the reads' placement is an EXACT suffix of the insert - a direct repeat at the element's ends,
    an att core / target-site duplication O, whose insertion "body O after O" is "O body before O" (M55) - the
    rotation is exact and is the only ALT whose haplotype is the reads' (hl O body O hr): the insert is rotated by
    that block. Otherwise the sequence is returned as it is. A row refine already wrote with its ALT rotated
    (`alt_rotated`, haplotype.canonical_placement) is returned as it is: its ALT reads at POS."""
    if str(getattr(r, "alt_rotated", "")) in ("1", "1.0", "True"):
        return seq
    try:
        o = int(r.orig_start)
    except (ValueError, TypeError, AttributeError):
        return seq
    if not (pos < o):
        return seq
    # refine records the EXACT part of a shift that continued with M68's approximate probes (exact_shift): only that
    # part is a rotation of the reads' haplotype; the probes' part keeps M68's unrotated ALT
    try:
        k = int(float(r.exact_shift))
    except (ValueError, TypeError, AttributeError):
        k = 0
    if 0 < k < o - pos and k <= len(seq):
        block = (fa.fetch(contig, o - k, o) or "").upper()
        return seq[len(seq) - k:] + seq[:len(seq) - k] if len(block) == k and seq.upper().endswith(block) else seq
    if o - pos > len(seq):
        return seq
    block = (fa.fetch(contig, pos, o) or "").upper()
    if len(block) == o - pos and seq.upper().endswith(block):
        return seq[len(seq) - len(block):] + seq[:len(seq) - len(block)]
    return seq


def _lookup_seq(seqs: dict, contig: str, start: int, size: int, tol: int = 1000, alt_id: str = "", by_hash: Optional[dict] = None):
    """The row's OWN exported sequence when it carries the pointer (`alt_seq`, M07), else the closest read-based
    sequence at the site.

    The distance key (position first, then length) TIES for two alleles of one site with equal-length sequences
    (2678_C INS_105_a4 / INS_107_a3: 3,429 bp each, 114 edits apart), so FASTA order decided and both records got
    one ALT; the pointer makes ownership literal. A partner-contig sequence (`by=alt_contig`) is never the ALT of
    a record (shuai, 2026-09-17: those sequences are evidence to compare the read-assembled insert against)."""
    if alt_id and by_hash:
        hit = by_hash.get(alt_id)
        if hit is not None:
            return hit
    best = None
    for entry in seqs.get(contig, []):
        s, seq = entry[0], entry[1]
        if len(entry) > 2 and entry[2]:
            continue
        if abs(s - start) <= tol and abs(len(seq) - size) <= max(50, 0.02 * size):
            # position first, so two nearby sites cannot take each other's sequence; length second, so the allele
            # that owns a sequence takes it (the fallback for rows without the pointer)
            key = (abs(s - start), abs(len(seq) - size))
            if best is None or key < best[0]:
                best = (key, seq)
    return best[1] if best else None


def _info_safe(v) -> str:
    """One INFO value (M168). VCF 4.2 reserves ';' (field separator), '=' (key / value), ',' (list separator) and
    whitespace; a value that carries one of them breaks the record for every parser (a ';'-joined block list written
    as SOURCE made each block after the first a bogus INFO key: bcftools "Invalid tag name"). The one mapping used for
    every free-text value: whitespace -> '_', ';' and ',' -> '|', '=' -> ':' (STATUS and GRAPH_OTHER used it already;
    the other free-text fields were written raw)."""
    return re.sub(r"\s+", "_", str(v)).replace(";", "|").replace(",", "|").replace("=", ":")


def _info_list(values) -> str:
    """A list-valued INFO field (header Number=.): each value made safe, the list ','-separated."""
    return ",".join(_info_safe(v) for v in values if str(v) != "")


def _event_info(r) -> list:
    """INFO fields of a translocation / dispersed-duplication row (finddel/translocation.py): EVENT links the source
    DEL and the target INS; empty for every other row (and for tables written before 2026-09-30)."""
    sv = r.get("svclass") if "svclass" in r else None
    if not isinstance(sv, str) or not sv:
        return []
    # `source` is the ';'-joined block list of haplotype.py (one block per placed host segment inside the ALT): a list
    # field in the VCF, one SOURCE value per block (M168)
    out = [f"EVENT={_info_safe(r.get('event_id'))}", f"SVCLASS={_info_safe(sv)}",
           "SOURCE=" + _info_list(str(r.get("source") or "").split(";")), f"SOURCE_STRAND={_info_safe(r.get('source_strand'))}"]
    afr = r.get("alt_from_reference")
    if str(r.get("type")) == "INS" and str(afr) in ("1", "1.0", "True"):
        out.append("ALT_FROM_REFERENCE")
    ph = r.get("tra_phased")
    if sv == "TRANSLOCATION" and ph is not None and not (isinstance(ph, float) and math.isnan(ph)) and str(ph) != "":
        out.append(f"TRA_PHASED={int(float(ph))}")
    srr = r.get("source_ref_reads")
    if sv == "DISPERSED_DUP" and isinstance(srr, str) and srr:
        out.append("SOURCE_REF_READS=" + _info_list(str(srr).replace(";", ",").split(",")))
    return out


def _is_lower(row, vt: str) -> bool:
    """An INS / REP whose inserted sequence is not fully assembled: SVLEN is a lower bound."""
    status = str(row.status) if "status" in row and isinstance(row.status, str) else ""
    return vt in ("INS", "REP") and (row["type"] in ("INS_PAIR", "REP_PAIR") or "unbridged" in status or "lower" in status)


def _revcomp(s: str) -> str:
    return s.translate(RC)[::-1]


def _row_identity(row) -> Optional[float]:
    """The median supporting read's alignment identity, the error rate a comparison of two of those reads has to
    tolerate (never the row's worst read: it may have lost its identity elsewhere in its alignment)."""
    v = row.get("id_median") if "id_median" in row else None
    try:
        return float(v) if v is not None and not pd.isna(v) else None
    except (TypeError, ValueError):
        return None


def _note(status, text: str) -> str:
    return (str(status) if isinstance(status, str) else "") + "; " + text


def _spanning(bam, contig, pos, flank=None, min_identity=0.995):
    """Reads that carry the REFERENCE configuration across pos (1-based): primary, not clipped there, and crossing
    the point by the one definition of a crossing read (`haplotype.crosses`: MARGIN = 200 placed bases on each
    side and fewer than LARGE = 50 inserted + deleted bases inside that window; the junction graph counts
    GRAPH_SUPPORT / GRAPH_REF with it). A read carrying ANY called event at this point - a CIGAR insertion, a CIGAR
    deletion of 50 bp or more, a split - is a carrier, not a reference read (M170: the rule was "no CIGAR deletion
    >= 1,000 bp anywhere in the read", so the carriers of insertions and of 50-999 bp deletions, the IS-sized
    events, were counted on the reference side of AF: stress_near s1 DEL 854470 SPANNING 63 for 37 reference
    reads, AF 0.29 for 0.42); an indel outside the window leaves the read a reference read HERE. The window is the
    crossing rule's, not a number of this function's own: with a wider window (300 bp before M170) the reference
    side lost reads the carriers' acceptance kept and AF sat +0.03 above the reads' own carrier fraction
    (stress_circle s1, 44 records; +0.014 at MARGIN, the residual being carriers the signals accept with anchors
    shorter than MARGIN). Secondary alignments are not reads at this locus (another read's copy of a repeated
    sequence): alignment_ok refuses them for every reader (shuai, 2026-09-18 here; the general rule 2026-11-04);
    before, they inflated the AF denominator at repeat borders."""
    from .haplotype import MARGIN, crosses
    from .signals import alignment_ok
    flank = MARGIN if flank is None else flank
    n = 0
    for a in bam.fetch(contig, max(0, pos - 1 - flank), pos + flank):
        if not alignment_ok(a, min_identity=min_identity):
            continue
        c = a.cigartuples
        clipped_here = (c[0][0] == 4 and abs(a.reference_start - pos) <= 50) or (c[-1][0] == 4 and abs(a.reference_end - pos) <= 50)
        if clipped_here:
            continue
        # the window [pos - 1 - flank, pos + flank] in 0-based coordinates: crosses() at j = pos - 1 with the right
        # margin one base longer, the span this function has always required
        if crosses(a.reference_start, a.reference_end, a.cigarstring, pos - 1, margin=flank, margin_r=flank + 1):
            n += 1
    return n


def _alt_observations(r, vt: str) -> list:
    """The allele's reads at each point where the record and the reference are both read: AF's observation points
    (FP_CATALOG M120). SPANNING counts the reference reads through ONE point (the crossing rule's window, MARGIN = 200
    bp on each side of a reference position, M170), and
    a read is an observation of the allele where it crosses ONE of its junctions. A BND has one junction (POS); an
    insertion two on the carrier haplotype (host | insert, insert | host: support_l, support_r), both at POS on the
    reference; a replacement / inversion two, at POS and END; a deletion / duplication one adjacency, which the
    reference shows at POS and at END (support at each). SUPPORT is the UNION of a record's reads, and an
    insertion's union read at two points against the reference at one was AF +0.09 too high on the stress sets."""
    s = int(r.support)
    if vt == "BND":
        return [s]
    if vt in ("DEL", "DUP"):
        return [s, s]
    sl, sr = (int(r[c]) if c in r and pd.notna(r[c]) else None for c in ("support_l", "support_r"))
    if sl is None or sr is None or sl + sr == 0:
        return [s, s]
    return [sl, sr]


def _site_points(r, vt: str) -> list:
    """Which of the site's observation points (`_alt_observations`) this row is read at. A two-point row (insertion,
    replacement, inversion, deletion, duplication) is read at both, [0, 1]. A one-sided row (BND) has ONE junction
    and is read at the point of that junction only: a CLIP_R_ONLY row's reads are clipped right of POS, the
    host | insert junction = the site's first point (support_l of a two-point row at that site); a CLIP_L_ONLY row's
    reads are clipped left of its POS, the insert | host (or, for a replacement, END-side) junction = the site's
    second point (support_r). Round 28: 2678_C 1007784."""
    if vt == "BND":
        return [1] if str(r.get("type", "")) == "CLIP_L_ONLY" else [0]
    return list(range(len(_alt_observations(r, vt))))


def _site_totals(rows) -> list:
    """A multi-allelic site's allele reads at each observation point (M120). `rows` = (points, observations) per row
    (`_site_points`, `_alt_observations`). The site's total at a point is the sum over the rows that ARE read at that
    point; a row with one point contributes nothing at the other. Before (round 28) the per-row lists were summed
    with zip, which truncates to the shortest list, so one one-sided BND row at a site collapsed every allele's
    total to ONE point while the record's AF still divided by TWO reference points: AF inflated for every allele of
    the site (2678_C 1007784 findel_INS_156: 58 / (47 + 74) = 0.479, two-point 58 / (86 + 74) = 0.363)."""
    tot: list = []
    for pts, obs in rows:
        for i, v in zip(pts, obs):
            tot.extend([0] * (i + 1 - len(tot)))
            tot[i] += v
    return tot


def _strands(bam, contig, pos, names, flank=2000, ends=None):
    """(forward, reverse) primary alignments of the row's listed reads overlapping pos +- flank: the audit's
    `one_strand` evidence (every supporting read on one strand is what a chimeric library artefact or a mapping
    artefact at a repeat edge looks like; a real event is read from both). None without a BAM or names."""
    if bam is None or not names or contig not in bam.references:
        return None
    want = set(names)
    seen, fwd, rev = set(), 0, 0
    for p_ in sorted({pos} | set(ends or ())):          # a split-read carrier's primary may sit at the far breakpoint
        for a in bam.fetch(contig, max(0, p_ - 1 - flank), p_ + flank):
            if a.is_secondary or a.is_supplementary or a.query_name not in want or a.query_name in seen:
                continue
            seen.add(a.query_name)
            if a.is_reverse:
                rev += 1
            else:
                fwd += 1
    return fwd, rev


def _est_id_median(bam, contig, pos, names, flank=2000, ends=None) -> Optional[float]:
    """Median over the row's listed reads of the alignment identity of the read's PRIMARY alignment with the read's own
    predicted error removed (`signals.estimated_identity`: with `confident_q` the identity over the bases of Phred >=
    confident_q; else observed identity + the WHOLE predicted error, the estimate, not the bound the bars compare), the value LOW_IDENTITY
    decides on in a platform profile with the credit (INFO EST_ID_MEDIAN). Reads are fetched by name as `_strands` does.
    None without a BAM, names, or any listed read with a computable identity."""
    if bam is None or not names or contig not in bam.references:
        return None
    from .signals import estimated_identity, read_identity
    want = set(names)
    seen, vals = set(), []
    for p_ in sorted({pos} | set(ends or ())):
        for a in bam.fetch(contig, max(0, p_ - 1 - flank), p_ + flank):
            if a.is_secondary or a.is_supplementary or a.query_name not in want or a.query_name in seen:
                continue
            seen.add(a.query_name)
            idt = estimated_identity(a, read_identity(a))
            if idt is not None:
                vals.append(idt)
    return statistics.median(vals) if vals else None


def _junction_evidence(r) -> list:
    """INFO from refine's `junction_ids` (2026-10-03): per junction the number of uniquely placed reads at identity
    >= 0.995 over the number placed (JUNCTION_N995), the median identity (JUNCTION_ID), and the audit's
    `junction_strain_mismatch` flag (>= 3 reads at >= 0.995 through one junction, none through the other with >= 2
    placed reads: the allele joins two genomes, 3589_C INS_16 / M10 / M12). Information only."""
    ji = r.get("junction_ids") if "junction_ids" in r else None
    if not isinstance(ji, str) or not ji:
        return []
    sides = {}
    for part in ji.split(";"):
        if ":" not in part:
            continue
        side, vals = part.split(":", 1)
        ids = [float(v) for v in vals.split(",") if v]
        if ids:
            sides[side] = ids
    if not sides:
        return []
    order = [s_ for s_ in ("R", "L") if s_ in sides]
    n995 = {s_: sum(1 for v in sides[s_] if v >= 0.995) for s_ in order}
    out = ["JUNCTION_N995=" + ",".join(f"{s_}:{n995[s_]}/{len(sides[s_])}" for s_ in order),
           "JUNCTION_ID=" + ",".join(f"{s_}:{statistics.median(sides[s_]):.4f}" for s_ in order)]
    if len(order) == 2:
        a_, b_ = order
        if (n995[a_] >= 3 and n995[b_] == 0 and len(sides[b_]) >= 2) or (n995[b_] >= 3 and n995[a_] == 0 and len(sides[a_]) >= 2):
            out.append("STRAIN_MISMATCH")
    return out


def _graph_info(r) -> list:
    """INFO from the junction graph's columns (finddel/graph.py): GRAPH_SUPPORT reads that chose the record's walk
    and cross its junction, GRAPH_REF reads choosing the reference across it, GRAPH_OTHER reads choosing another
    chosen walk across it, GRAPH_AF, GRAPH_STATUS. The records the graph did not choose are not printed
    (refine_status graph_unsupported / graph_duplicate)."""
    v = r.get("graph_status") if "graph_status" in r else None
    if not isinstance(v, str) or v in ("", "nan", "untested"):
        return []
    out = []
    for col, tag in (("graph_support", "GRAPH_SUPPORT"), ("graph_ref", "GRAPH_REF")):
        x = r.get(col)
        if x is not None and not (isinstance(x, float) and math.isnan(x)) and str(x) not in ("", "nan"):
            out.append(f"{tag}={int(float(x))}")
    oth = r.get("graph_other")
    if isinstance(oth, str) and oth and oth != "nan":
        out.append("GRAPH_OTHER=" + _info_safe(oth))
    af = _f(r.get("graph_af"))
    if af is not None:
        out.append(f"GRAPH_AF={af}")
    out.append(f"GRAPH_STATUS={v}")
    return out


def _interval_depth_ratio(bam, contig, a, b, contig_len, n_points=20, flank=20000, margin=1000):
    """Median primary depth inside [a, b] over the median depth of the two flanks (each `flank` bp, `margin` away
    from the breakpoints). A deletion carried by a fraction f of the molecules leaves the interval at ~(1 - f) of
    the flank depth; a junction between two distant loci (rearrangement, misassembly) leaves it untouched."""
    def dep(p):
        return bam.count(contig, p - 1, p, read_callback=lambda r: not r.is_secondary and not r.is_supplementary)
    def med(xs):
        xs = sorted(xs); return xs[len(xs) // 2] if xs else 0
    inside = [dep(a + int((b - a) * k / (n_points + 1))) for k in range(1, n_points + 1)]
    pts = [p for p in range(max(1, a - flank), a - margin, max(1, (flank - margin) // 5))] + \
          [p for p in range(b + margin, min(contig_len, b + flank), max(1, (flank - margin) // 5))]
    fl = [dep(p) for p in pts]
    return (med(inside) / med(fl)) if fl and med(fl) > 0 else None, med(inside), med(fl)


def _closure(status: str, row_type: str, vt: str):
    """How a resolved INS / REP sequence was closed, read off the status text (a report-layer tier, shuai 2026-09-17):
    reentry_both  - both sides extended independently and each re-entered the reference at the partner breakpoint
    reentry_one   - one side walked the whole insertion and re-entered at the partner breakpoint (no longer
                    produced since round 14: shuai, the corroboration must reach the closure; kept for old tables)
    reentry_self  - a one-sided breakpoint whose walk crossed the whole insertion and walked off into the host at
                    that same breakpoint (2026-10-09, `extend.self_reentry`; round 5's tables: a read whose own soft
                    clip did so). Like reentry_both it has no meeting window of two walks, so WEAK_CLOSURE (defined
                    for overlap closures, M147) does not apply; its read evidence is the graph's per-junction count
                    (R1: >= 1 of the sample's reads crossing each junction, min support distinct ones)
    spanning_read - also a two-sided site closed by a read crossing it (CIGAR_INS / SPLIT_INS, round 14) whose
                    insert the clipped tails of both sides fit
    overlap       - the two extended tails only overlap each other (proves they join, not that they land right)
    partner_contig - read off an alternative-allele contig aligned back to this contig
    spanning_read - exact size and sequence from reads that span the whole event
    Returns (method, overlap_bp or None, dangle "r,l" or None)."""
    st = status or ""
    if "via alternative contig" in st:
        return "partner_contig", None, None
    if "reentry both sides" in st or "re-entry at both partner breakpoints" in st:
        return "reentry_both", None, None
    if "reentry from" in st or "re-entry at partner breakpoint" in st:
        return "reentry_one", None, None
    if "re-entry at its own breakpoint" in st:
        return "reentry_self", None, None
    if "closed by a crossing read" in st:
        return "spanning_read", None, None
    m = re.search(r"overlap[= ](\d+)", st) or re.search(r"tail overlap \((\d+) bp\)", st)
    if m:
        d = re.search(r"dangle=(\d+),(\d+)", st)
        return "overlap", int(m.group(1)), (f"{d.group(1)},{d.group(2)}" if d else None)
    if row_type in ("INS", "REP") and vt in ("INS", "REP"):
        return "spanning_read", None, None
    return None, None, None


def _row_problem(contig, start, end, vtype, contig_len, size: Optional[int] = None) -> Optional[str]:
    """Why this candidate row cannot become a VCF record, or None when it is usable.

    Bad rows exist: a split alignment whose two segments overlap on the READ (which happens inside tandem
    repeats, where the aligner may extend both segments through the same bases) yields a reference interval
    running backwards. Such a row is reported and skipped instead of aborting the whole VCF."""
    if contig_len is None:
        return "contig not in the reference"
    if start < 1 or start > contig_len:
        return f"start {start} outside 1-{contig_len}"
    if end < 1 or end > contig_len:
        return f"end {end} outside 1-{contig_len}"
    if vtype in ("DEL", "REP", "INV", "DUP") and end < start:
        return f"end {end} before start {start}"
    if vtype in ("DEL", "REP", "DUP") and size is not None and end - start + 1 != size:
        # a deletion's size IS its interval; a disagreement means the row mixed signals of different events
        # (2026-09-17, susan 2678_C) and is reported, not written
        return f"interval {end - start + 1} bp but size {size} bp"
    return None


def write_vcf(table: str, ref_fasta: str, out_path: str, sample: str = "SAMPLE", min_support: int = 2,
              ins_fastas=None, baseline_identity: Optional[float] = None, include_low_identity: bool = True,
              bam_path: Optional[str] = None, homolog_identity: float = 0.95,
              homolog_coverage: float = 0.5, depth_check_min: int = 10000, circle=None) -> int:
    from .candidates import load_candidates
    from .tandem import require_trf
    require_trf()                                    # TANDEM_REPEAT and the GFF3 are TRF's; no fallback
    df = load_candidates(table)                      # name columns str: a numeric contig must match the reference's
    fa = pysam.FastaFile(ref_fasta)
    bam = pysam.AlignmentFile(bam_path, "rb") if bam_path else None
    # refine writes the ALTs it rotated (haplotype.canonical_placement) beside its table: read them whatever the
    # caller listed
    beside = table + ".ins.fa"
    if os.path.exists(beside) and beside not in (ins_fastas or []):
        ins_fastas = list(ins_fastas or []) + [beside]
    seqs, partial, by_hash = _seqs_from_fasta(ins_fastas)
    df = df[df["type"].isin(VCF_TYPES) & (df.get("edge", 0) == 0) & (df.support >= min_support)].copy()
    n_repeat = n_mixed = n_shared = n_dissolved = n_partial_ops = n_graph = 0
    # M13 (round 22): a one-sided row with no junction evidence left must never print PASS (2678_C BND_49, round-11
    # audit: PASS, SUPPORT 14, ALT "C." - its clipped "tail" IS the reference flank). The row's own tail decides, not
    # a status string (shuai, 2026-10-06): every one-sided producer (haplotype.rows_from_path, cmd_extend's split of a
    # pair no walk joined, refine.one_sided_rewrite) writes the row's KNOWN TAIL as `size`, and cmd_extend writes none
    # for a side whose seed trimming took below 200 bp (that side IS the reference flank). A row whose own tail is
    # empty is dropped with a counter unless refine found a supporting read after all; a row carrying a tail prints
    # as a BND with it, however short (circle_s3 148035's 151 bp seed is the start of an insertion, too short to walk
    # from, not reference flank). The drop read the PAIR's status before, which both split rows inherit: a short real
    # seed and a long seed beside a dissolved other side (M40's shape) were dropped. A table written before the
    # haplotype-first series keeps the clip median in `size`: its dissolved rows are not recognised here.
    if "size" in df.columns:
        tail_len = pd.to_numeric(df["size"], errors="coerce")
        diss = df["type"].isin(("CLIP_R_ONLY", "CLIP_L_ONLY")) & (tail_len == 0)
        if "refine_status" in df.columns:
            diss &= df.refine_status.astype(str) != "unique"
        n_dissolved = int(diss.sum())
        df = df[~diss].copy()
    if "refine_status" in df.columns:
        # shuai (2026-09-16): a call with one junction inside a repeat and the other unique is most likely an alignment
        # shift at the repeat's edge, so `mixed` rows are dropped together with `repeat` rows (both stay in the TSV)
        # `graph_unsupported` / `graph_duplicate`: no chosen walk of the junction graph holds the row (finddel/graph.py)
        st = df.refine_status.astype(str)
        n_repeat, n_mixed = int((st == "repeat").sum()), int((st == "mixed").sum())
        n_graph = int(st.isin(("graph_unsupported", "graph_duplicate", "explained")).sum())
        # `shared_segment`: a one-sided row whose reads leave the contig at both ends of a [repeat copy + flank]
        # block, reads of another genome sharing that block (finddel/refine.py, shared_segment_rows; round 19, M38)
        n_shared = int((st == "shared_segment").sum())
        # `partial_operations`: every carrier's operations are part of a spanning net claim of an array (M67)
        n_partial_ops = int((st == "partial_operations").sum())
        # round 28, 6a: a row the junction graph CHOSE prints whatever refine's pre-graph verdict was - the dropped set
        # applies to unselected rows only (a `repeat` row whose operation a chosen compound walk holds, 6b; a `mixed`
        # row decide_table did not relabel). The graph is the decision; refine's verdict is its annotation.
        selected = df["graph_status"].astype(str).eq("selected") if "graph_status" in df.columns else pd.Series(False, index=df.index)
        n_kept = int((st.isin(_REFINE_DROPPED) & selected).sum())
        if n_kept:
            print(f"[vcf] {n_kept} row(s) with a dropped refine verdict kept: a chosen walk of the junction graph holds them", file=sys.stderr)
        df = df[~(st.isin(_REFINE_DROPPED) & ~selected)].copy()
        # M13 (round 22): the disposition of a refine verdict is a WHITELIST. Every verdict this version knows is
        # explicitly dropped (above), filtered (inconsistent) or printed; a verdict NOT in either list - a future
        # refine's word this exporter has never heard - is FILTER REFINE_UNKNOWN with a warning, never a silent
        # PASS and never a silent drop.
        unknown = sorted(set(st) - _REFINE_DROPPED - _REFINE_PRINTED)
        if unknown:
            print(f"[vcf] WARNING: unknown refine verdict(s) {unknown}: FILTER REFINE_UNKNOWN", file=sys.stderr)
        n_inconsistent = int((st == "inconsistent").sum())
        if n_inconsistent:
            # 2026-09-24: refine's `inconsistent` (the deciding read places the junction elsewhere) was printed PASS
            # with an INFO note only (2678_C: 7 such records); it is a FILTER now, REFINE_INCONSISTENT, with the
            # reads' placement in REFINE_POS. Not dropped: dropping hid these rows for a round while they were `repeat`
            print(f"[vcf] {n_inconsistent} row(s) whose reads place the junction elsewhere: FILTER REFINE_INCONSISTENT", file=sys.stderr)
    df["vtype"] = df["type"].map(VCF_TYPES)
    # a table whose status column is empty loads it as float64 (2026-09-19)
    if "status" not in df.columns:
        df["status"] = ""
    df["status"] = df["status"].astype(object)
    # table order for numbering the records; the FILE order is decided on the written POS (`_sort_lines`, M167)
    df = df.sort_values(["contig", "start"])
    hdr = ["##fileformat=VCFv4.2", "##source=Finddel", f"##reference={ref_fasta}"]
    for c, L in zip(fa.references, fa.lengths):
        hdr.append(f"##contig=<ID={c},length={L}>")
    hdr += [
        '##ALT=<ID=DEL,Description="Deletion">', '##ALT=<ID=INS,Description="Insertion of novel sequence">',
        '##ALT=<ID=INV,Description="Inversion">', '##ALT=<ID=REP,Description="Replacement: deletion plus insertion of novel sequence">',
        '##ALT=<ID=DUP:TANDEM,Description="Tandem duplication of [POS+1, END] (reads leave the reference after END and re-enter at POS+1; also the junction of the excised circular form)">',
        '##INFO=<ID=COPIES,Number=.,Type=Integer,Description="DUP only: total copy numbers seen as CIGAR insertions at the junction (reference copy included)">',
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="DEL, INS, INV, REP, DUP or BND (one-sided breakpoint: reads leave or enter the reference here and the other side is unknown)">',
        '##INFO=<ID=ONE_SIDED,Number=1,Type=String,Description="BND only: R = reads leave the reference after POS into the ALT tail (ALT = REF+tail+.), L = reads enter the reference at POS after the tail (ALT = .+tail+REF); one ALT per tail allele">',
        '##INFO=<ID=END,Number=1,Type=Integer,Description="1-based position of the last affected reference base">',
        '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="Deleted bases (negative) for DEL, inserted bases for INS, inverted bases for INV; for REP the REF/ALT length difference (symbolic <REP>: deleted bases, negative)">',
        '##INFO=<ID=INSLEN,Number=1,Type=Integer,Description="Inserted bases (INS and REP)">',
        '##INFO=<ID=LOWER_BOUND,Number=0,Type=Flag,Description="Insertion not fully assembled: INSLEN/SVLEN is a lower bound">',
        '##INFO=<ID=PARTIAL_R,Number=.,Type=Integer,Description="Known sequence leaving the reference at POS, one length per tail allele (records PARTIAL side=R in the companion insertion FASTA)">',
        '##INFO=<ID=PARTIAL_L,Number=.,Type=Integer,Description="Known sequence entering the reference at END, one length per tail allele (records PARTIAL side=L in the companion insertion FASTA)">',
        '##INFO=<ID=ALLELES,Number=1,Type=Integer,Description="Number of distinct inserted alleles seen in the clipped tails (multi-allelic insertion site)">',
        '##INFO=<ID=SUPPORT,Number=1,Type=Integer,Description="Unique supporting reads">',
        '##INFO=<ID=SUPPORT_L,Number=1,Type=Integer,Description="Supporting reads at the left breakpoint / junction A">',
        '##INFO=<ID=SUPPORT_R,Number=1,Type=Integer,Description="Supporting reads at the right breakpoint / junction B">',
        '##INFO=<ID=AF,Number=1,Type=Float,Description="Allele fraction: the allele\'s reads over all reads, counted at the same points (each junction of the record, and the reference at POS / END: SPANNING / SPANNING_END), or alternative-contig reads">',
        '##INFO=<ID=SPANNING,Number=1,Type=Integer,Description="Reference reads at POS: primary alignments at identity >= 0.995 crossing POS by the crossing rule (200 placed bases on each side, fewer than 50 inserted + deleted bases inside that window, no clip at POS); a read carrying any called event there (a CIGAR insertion or deletion of >= 50 bp, a split) is a carrier and is not counted">',
        '##INFO=<ID=SPANNING_END,Number=1,Type=Integer,Description="Reference reads at END + 1 (DEL / REP / DUP / INV), counted like SPANNING at POS; the second reference point of AF for these records">',
        '##INFO=<ID=HUB,Number=1,Type=Integer,Description="Other distant loci that primary split reads join to this event\'s breakpoints (partner groups of >= min support reads, the event\'s own partner excluded). A deletion breakpoint normally has one partner; a hub of several at MAPQ 60 with the interval still covered is a rearrangement hotspot or an assembly chimera point, not a loss of sequence. Information only, no reclassification">',
        '##INFO=<ID=HUB_PARTNERS,Number=.,Type=String,Description="Up to five hub partners as position:reads or contig:reads">',
        '##INFO=<ID=EVENT,Number=1,Type=String,Description="ID of the event this record belongs to: the source DEL and the target INS of a translocation share it (finddel/translocation.py)">',
        '##INFO=<ID=HAP,Number=1,Type=String,Description="Compound-haplotype group (H<k>): the records sharing it are operations of ONE haplotype, carried by the same molecules - at least min support reads carry every member in one alignment and every carrier that spans another member carries that member too (a compound walk chosen by the junction graph, finddel/graph.py; the rule of M78). One record per operation is kept. Information only">',
        '##INFO=<ID=HAP_MEMBERS,Number=.,Type=String,Description="IDs of the other records of this HAP group that this VCF prints (. when every other member was dropped by a later pass)">',
        '##INFO=<ID=STRANDS,Number=2,Type=Integer,Description="Forward,reverse primary alignments of the record\'s listed supporting reads at POS (and at END for DEL / REP / INV / DUP; up to 50 reads). Every read on one strand is the audit\'s one_strand flag; information only">',
        '##INFO=<ID=JUNCTION_N995,Number=.,Type=String,Description="Per junction (R: reads leaving the reference, L: reads re-entering): uniquely placed supporting reads whose anchor identity at this locus is >= 0.995 / reads placed, from finddel refine (up to its read budget per junction). 0/n at a junction with n >= 2 means only a related strain\'s reads carry it (the audit\'s relative_strain flag); information only">',
        '##INFO=<ID=JUNCTION_ID,Number=.,Type=String,Description="Per junction the median anchor identity of the uniquely placed supporting reads (R:x,L:y)">',
        '##INFO=<ID=STRAIN_MISMATCH,Number=0,Type=Flag,Description="One junction carried by >= 3 reads at identity >= 0.995, the other by none at >= 0.995 among >= 2 placed reads: the allele joins two genomes (the audit\'s junction_strain_mismatch rule; 3589_C INS_16, M10 / M12). Information only, never a filter">',
        '##INFO=<ID=GRAPH_SUPPORT,Number=1,Type=Integer,Description="Junction graph (finddel refine, finddel/graph.py): reads that fit the walk holding this record strictly better than every other chosen walk and cross this record\'s junction">',
        '##INFO=<ID=GRAPH_REF,Number=1,Type=Integer,Description="Junction graph: reads choosing the reference walk across this record\'s junction">',
        '##INFO=<ID=GRAPH_OTHER,Number=.,Type=String,Description="Junction graph: reads choosing another chosen walk across this record\'s junction (walk:reads)">',
        '##INFO=<ID=GRAPH_AF,Number=1,Type=Float,Description="Junction graph: GRAPH_SUPPORT / (GRAPH_SUPPORT + GRAPH_REF)">',
        '##INFO=<ID=GRAPH_STATUS,Number=1,Type=String,Description="Junction graph: selected (a chosen walk holds every junction of this record), demoted (the walk stands at one junction only: reported as that one-sided breakpoint, BND), duplicate (its reads chose a walk of the same event), unsupported. Only selected and demoted records are printed">',
        '##INFO=<ID=SVCLASS,Number=1,Type=String,Description="TRANSLOCATION = a contig segment cut from SOURCE and inserted here (three junctions: the source excision and the two target junctions); DISPERSED_DUP = the segment copied here, the source intact (the two target junctions only). A cut-and-paste admits two readings (the segment moved past the spacer between source and target, or the spacer moved the other way); the one moving fewer bases is written">',
        '##INFO=<ID=SOURCE,Number=.,Type=String,Description="The contig segment(s) the inserted sequence of this event comes from, as contig:start-end:strand (1-based), one value per placed block in ALT order">',
        '##INFO=<ID=SOURCE_STRAND,Number=1,Type=String,Description="+ the segment is inserted in its reference orientation, - reverse-complemented">',
        '##INFO=<ID=ALT_FROM_REFERENCE,Number=0,Type=Flag,Description="No read spans the whole inserted segment (it is longer than the reads): the ALT is the reference SOURCE sequence, both of its ends proven by the target junction reads">',
        '##INFO=<ID=TRA_PHASED,Number=1,Type=Integer,Description="Reads carrying the source excision junction together with a target junction (possible only when source and target lie closer than a read); information only">',
        '##INFO=<ID=SOURCE_REF_READS,Number=2,Type=Integer,Description="DISPERSED_DUP: primary reads carrying the reference order across the source start and end; information only (depth is not evidence)">',
        '##INFO=<ID=ALT_READS,Number=1,Type=Integer,Description="Reads on the alternative contig spanning the alternative junction">',
        '##INFO=<ID=PARTNER,Number=.,Type=String,Description="Alternative-allele contigs that carry the variant arrangement">',
        '##INFO=<ID=ID_MEDIAN,Number=1,Type=Float,Description="Median alignment identity of supporting reads (event gap excluded)">',
        '##INFO=<ID=ID_MIN,Number=1,Type=Float,Description="Minimum alignment identity of supporting reads">',
        '##INFO=<ID=ID_MAX,Number=1,Type=Float,Description="Maximum alignment identity of supporting reads">',
        '##INFO=<ID=OUTER,Number=2,Type=Integer,Description="INV: outer breakpoints (last base before / first base after the inverted-repeat-flanked region)">',
        '##INFO=<ID=INNER,Number=2,Type=Integer,Description="INV: inner edges of the flanking inverted repeats (where clipped reads stop matching); POS/END give the outer, biologically inverted segment">',
        '##INFO=<ID=TANDEM_REPEAT,Number=.,Type=String,Description="Tandem repeat at a breakpoint, as start-end:unit:copies:identity, detected by Tandem Repeats Finder 4.09 (Benson 1999; parameters 2 7 7 80 10 50 2000) on the reference: unit = TRF consensus size (2-2000 bp, TRF ceiling), copies = TRF copy number rounded, identity = TRF percent matches between adjacent copies / 100. Harmonics dropped; a larger period listed after an array and containing it is that array\'s higher-order repeat. Decided by refine at the final placement (finddel/tandem.py). Information only: inside a tandem repeat the event\'s placement among the copies is a convention, and a repeat longer than the reads limits what any read can prove">',
        '##INFO=<ID=TR_CLASS,Number=1,Type=String,Description="Is the event a copy-number change of a tandem repeat? Decided by SEQUENCE on both haplotypes (finddel/tandem.tandem_classes): S = the deleted or inserted sequence, the arrays = TRF on the reference and on the ALT haplotype at the breakpoints; S is an array\'s units when it aligns into the unit tandem (any rotation) within the error the array\'s own copies and the reads allow; a plain duplication of the reference segment adjacent to the breakpoint, or its reversal, counts as a copy-number change although no haplotype holds 3 copies. class:kind:start-end:unit:copy change:identity of S to the units:share of S explained. class = copy_number (S is >= one unit, inside the array, a copy remains) / whole_array (S is units, no copy remains: the whole array deleted or a new array inserted) / sub_unit (shorter than one unit) / partial (array units explain part of S, e.g. a deletion past the array end) / in_array (S is not the units: e.g. an element inserted into a microsatellite) / untested (no sequence: symbolic, lower bound, breakend, inversion). kind = STR (unit 2-6 bp) or VNTR (>= 7 bp). Information only, never a filter">',
        '##INFO=<ID=STATUS,Number=1,Type=String,Description="Finddel evidence status">',
        '##INFO=<ID=READS,Number=.,Type=String,Description="Up to five supporting read names">',
        '##INFO=<ID=REFINE_READ,Number=.,Type=String,Description="Read(s) re-aligned to test the breakpoints (finddel refine); repeat-caused calls were removed">',
        '##INFO=<ID=REFINE_STATUS,Number=1,Type=String,Description="finddel refine verdict when not unique: short_anchor, inconsistent (read does not support the reported junction), no_read, one_sided (a two-sided call whose far junction lay in a repeat, reduced to the uniquely placed breakpoint: BND with the read tail); repeat and mixed rows are not written">',
        '##INFO=<ID=PRECISE,Number=0,Type=Flag,Description="Breakpoints re-aligned base by base from a uniquely placed read (finddel refine)">',
        '##INFO=<ID=HOMLEN,Number=1,Type=Integer,Description="Micro-homology at the deletion breakpoints; POS/END give the leftmost placement">',
        '##INFO=<ID=ARRAY,Number=1,Type=String,Description="The deleted block is a block of this tandem array (start-end:unit length): which units are missing is not decided by any read, so POS is the array first base (finddel/normalize.py)">',
        '##INFO=<ID=ORIG_POS,Number=2,Type=Integer,Description="start,end before finddel refine moved the breakpoints">',
        '##INFO=<ID=JUNCTION_ASYM,Number=1,Type=Integer,Description="INV: bases by which the two independently re-aligned junctions disagree with the reported outer segment (recombination-site asymmetry); POS/END keep the outer edges">',
        '##INFO=<ID=SITE_ALLELES,Number=1,Type=Integer,Description="Number of distinct inserted alleles at this site; one record per allele (IDs _a1, _a2, ...), AF = allele reads / (all reads at the breakpoint)">',
        '##INFO=<ID=ALLELE,Number=1,Type=Integer,Description="Allele index at a multi-allelic site">',
        '##INFO=<ID=ALT_CONTIGS,Number=.,Type=String,Description="Other contigs on which the breakpoint anchor places equally well (alternative alleles / related strains in non-competitive mode); not a repeat verdict">',
        '##FILTER=<ID=LOW_IDENTITY,Description="Supporting reads below 99.5% identity: likely a related strain, not the reference strain">',
        '##FILTER=<ID=LOWER_BOUND,Description="Insertion size is a lower bound (not bridged)">',
        '##FILTER=<ID=REFINE_INCONSISTENT,Description="finddel refine: the deciding read places the junction more than max_shift from the record (REFINE_POS); the record is not supported as written">',
        '##FILTER=<ID=REFINE_UNKNOWN,Description="finddel refine wrote a verdict this exporter does not know; the record is printed but not vouched for">',
        '##INFO=<ID=REFINE_POS,Number=2,Type=Integer,Description="where the refine read(s) place the junction(s) of a REFINE_INCONSISTENT record (start,end)">',
        '##FILTER=<ID=WEAK_CLOSURE,Description="Insertion closed only by an overlap of the two extended tails, and fewer than min support reads cross the walks\' meeting window (CLOSURE_READS; none counted = no read evidence for the join): the join is shown by the walks, not by reads">',
        '##FILTER=<ID=PARTNER_HOMOLOG,Description="The partner contig at this site aligns at below 95% identity (overall or at a flank) or over less than half of the event flanks: a homologous region of another organism; a read-based site with such a partner was not extended">',
        '##INFO=<ID=PARTNER_COVERAGE,Number=1,Type=Float,Description="Fraction of the two 20 kb flanks of the event (or of the partner non-event length, if shorter) that the partner contig aligns to">',
        '##INFO=<ID=PARTNER_IDENTITY,Number=1,Type=Float,Description="Length-weighted identity of the partner contig to this contig over the aligned blocks around the event (alternative-contig calls)">',
        '##INFO=<ID=PARTNER_FLANK_IDENTITY,Number=1,Type=Float,Description="Lowest identity of the two partner blocks flanking the event">',
        '##INFO=<ID=DEPTH_RATIO,Number=1,Type=Float,Description="DEL >= 10 kb: median primary depth inside the interval over the flank depth, for the reader (a deletion at allele fraction f leaves about 1-f; a junction between distant loci leaves the interval untouched)">',
        '##INFO=<ID=EXPECTED_DEPTH_RATIO,Number=1,Type=Float,Description="1 - AF: the interval depth a real deletion of this allele fraction would leave">',
        '##INFO=<ID=PARTNER_CLASS,Number=1,Type=String,Description="allele: the partner contig is an alternative allele of this genome (>= 95% identity overall and at both flanks, >= 50% of the flanks aligned); homolog: another organism, extension stopped">',
        '##INFO=<ID=PARTNER_EVENT,Number=1,Type=String,Description="Event read off the alternative contig at this site (TYPE:size), corroborating the read-based call">',
        '##INFO=<ID=PARTNER_MATCH,Number=2,Type=Float,Description="Identity and covered fraction of the read-assembled insert against the partner contig insert (ortholog evidence)">',
        '##INFO=<ID=CLOSURE,Number=1,Type=String,Description="How a resolved INS/REP sequence was closed: reentry_both (both sides re-entered the reference at the partner breakpoint; strongest), reentry_one, reentry_self (a one-sided breakpoint whose walk crossed the whole insertion and walked off into the host at that same breakpoint; in round-5 tables a read whose own soft clip did so), overlap (tails overlap only; weakest), partner_contig (alternative-allele contig), spanning_read (reads span the event)">',
        '##INFO=<ID=CROSSED,Number=1,Type=Integer,Description="CLOSURE=reentry_self of round-5 tables only: reads whose own soft clip spans the whole insertion and re-enters the reference at this breakpoint (information only, no filter depends on it; a walked self re-entry writes none, GRAPH_SUPPORT counts its reads)">',
        '##INFO=<ID=OVERLAP,Number=1,Type=Integer,Description="Overlap between the two extended tails (bp) when CLOSURE=overlap (information: its length is where the walks\' read steps happened to end)">',
        '##INFO=<ID=CLOSURE_READS,Number=1,Type=Integer,Description="CLOSURE=overlap: reads crossing the walks\' meeting window on the joined haplotype (200 placed bases on each side of every base of the window, fewer than 50 indel bases there; the weakest base counts), among the pool reads that polish the allele. Below min support: WEAK_CLOSURE">',
        '##INFO=<ID=DANGLE,Number=2,Type=Integer,Description="CLOSURE=overlap: unaligned bases between the overlap and the end of the R tail, and between the start of the L tail and the overlap (the join is only accepted when both are <= 50)">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype (not called for metagenomes)">',
    ]
    if platform.active().error_credit:
        # the relatedness readings are on the evidence identity (`signals.evidence_identity`)
        for i_, h_ in enumerate(hdr):
            if h_.startswith("##FILTER=<ID=LOW_IDENTITY"):
                hdr[i_] = ('##FILTER=<ID=LOW_IDENTITY,Description="EST_ID_MEDIAN (median over the supporting reads of the alignment '
                           'identity with the read\'s own predicted error removed; ID_MEDIAN where EST_ID_MEDIAN is absent) below '
                           '99.5%: likely a related strain, not the reference strain">')
                if platform.active().confident_q:
                    hdr[i_] = ('##FILTER=<ID=LOW_IDENTITY,Description="EST_ID_MEDIAN (median over the supporting reads of the alignment '
                               f'identity over the reads\' bases of Phred >= {platform.active().confident_q}; ID_MEDIAN where EST_ID_MEDIAN is absent) below '
                               '99.5%: likely a related strain, not the reference strain">')
            elif h_.startswith("##INFO=<ID=ID_MEDIAN"):
                hdr[i_] = h_ + '\n##INFO=<ID=EST_ID_MEDIAN,Number=1,Type=Float,Description="Median over the supporting reads of the alignment identity with the read\'s own predicted error removed (observed identity + the whole predicted error, mean 10^(-Q/10) of the aligned bases + small indel bases minus events, per aligned column); the estimate, not the lower bound the identity bars compare; what LOW_IDENTITY decides on">'
                if platform.active().confident_q:
                    hdr[i_] = h_ + ('\n##INFO=<ID=EST_ID_MEDIAN,Number=1,Type=Float,Description="Median over the supporting reads of the alignment '
                                    f'identity over the reads\' bases of Phred >= {platform.active().confident_q} (mismatches at those bases + small '
                                    'indel events whose flanking bases are all of that quality, per confident aligned column); the estimate of the molecule\'s '
                                    'identity and the value the identity bars compare; what LOW_IDENTITY decides on">')
            elif h_.startswith("##INFO=<ID=JUNCTION_ID"):
                hdr[i_] = h_.replace("median anchor identity", "median anchor identity with the reads\' own predicted error removed")
            elif h_.startswith("##INFO=<ID=JUNCTION_N995"):
                hdr[i_] = h_.replace("identity at this locus is >= 0.995", "identity at this locus, with the reads\' own predicted error removed, is >= 0.995")
            elif h_.startswith("##INFO=<ID=SPANNING,"):
                hdr[i_] = h_.replace("at identity >= 0.995", "at identity (the read\'s own predicted error removed) >= 0.995")
    if circle is not None:
        # the circle test (finddel/circle.py, shuai 2026-09-25): only when a read pool is given
        from .circle import HEADER as CIRC_HEADER
        hdr[-1:-1] = CIRC_HEADER
    if baseline_identity is not None:
        hdr.append(f"##finddel_baseline_identity_median={baseline_identity}")
    lines = []
    id_of_row: dict = {}
    n = 0
    skipped = []
    n_size_from_seq = 0   # records whose ALT is not the length the row claimed; SVLEN follows the sequence
    n_untailed = 0        # one-sided rows claiming a known tail that no record of their own reads holds
    n_circ = {}           # circle test outcomes (finddel/circle.py)
    n_xs = 0              # records whose walk used other samples' reads (INFO CROSS_SAMPLE)
    circ_items = []       # (line index, element, contig, flank left, flank right, record type)
    # multi-allelic sites: rows sharing site_id; per-allele AF uses the site's total supporting reads
    site_total = {}       # the site's alleles' reads at each observation point (`_alt_observations`, M120)
    if "site_id" in df.columns:
        for sid, grp in df[df.site_id.astype(str) != ""].groupby(df.site_id.astype(str)):
            site_total[sid] = _site_totals((_site_points(g, g.vtype), _alt_observations(g, g.vtype))
                                           for _, g in grp.iterrows())
    lengths = dict(zip(fa.references, fa.lengths))
    # tandem-array context at every record's breakpoints (shuai 2026-09-30): INFO only, never a filter -
    # tandem events are not this project's targets, but an array at a breakpoint warns the reader that the
    # placement among copies is a convention (and, when the array outruns the reads, that no read can prove
    # which copies changed). refine decides it at the row's final placement (refine.annotate_tandem, column
    # tandem_repeat); a table refine did not write gets the same function here.
    from .normalize import RefSeq
    from .tandem import annotate
    ref_cache = RefSeq(fa, keep=4)
    has_tandem = "tandem_repeat" in df.columns
    tr_items = {}         # contig -> [(line index, (pos, deleted length, inserted sequence, read identity))]

    def _cell(r, col):
        v = r.get(col, "")
        return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
    for i, r in df.iterrows():
        c, start, end, vt = r.contig, int(r.start), int(r.end), r.vtype
        problem = _row_problem(c, start, end, vt, lengths.get(c), int(r["size"]) if vt in ("DEL", "REP", "DUP") and pd.notna(r.get("size")) else None)
        if problem is not None:
            skipped.append(f"{c}:{start}-{end} {r['type']} ({problem})")
            continue
        L = lengths[c]
        size = int(r["size"]) if pd.notna(r["size"]) else 0
        ins_len = int(r.ins_size) if "ins_size" in r and pd.notna(r.ins_size) else 0
        status = str(r.status) if "status" in r and isinstance(r.status, str) else ""
        lower = _is_lower(r, vt)
        seq = _lookup_seq(seqs, c, start, ins_len if vt == "REP" else size, alt_id=_alt_id(r), by_hash=by_hash)
        if seq is None and vt == "INS":
            from .translocation import alt_from_reference
            seq = alt_from_reference(fa, r)          # a host segment linked from its two junctions (refine)
        info = [f"SVTYPE={vt}"]
        filt = []
        if vt == "DEL":
            pos = max(start - 1, 1)
            ref_seq = fa.fetch(c, pos - 1, end) if end - pos + 1 <= MAX_SEQ else fa.fetch(c, pos - 1, pos)
            alt = fa.fetch(c, pos - 1, pos) if end - pos + 1 <= MAX_SEQ else "<DEL>"
            info += [f"END={end}", f"SVLEN={-size}"]
        elif vt == "INS":
            pos = start
            anchor = fa.fetch(c, pos - 1, pos)
            seq = _rotate_for_shift(fa, c, r, pos, seq) if seq and not lower else seq
            if seq and not lower and len(seq) <= MAX_SEQ:
                ref_seq, alt = anchor, anchor + seq
                # SVLEN describes the ALT it is written beside: a record carrying a sequence states that sequence's
                # length, not a statistic over the reads (which is what a symbolic record legitimately reports)
                if len(seq) != size:
                    n_size_from_seq += 1
                size = len(seq)
            else:
                ref_seq, alt = anchor, "<INS>"
            info += [f"END={pos}", f"SVLEN={size}", f"INSLEN={size}"]
            if lower:
                info.append("LOWER_BOUND"); filt.append("LOWER_BOUND")
                pr, pl = _partial_lens(partial, c, start)
                if pr: info.append("PARTIAL_R=" + ",".join(map(str, pr)))
                if pl: info.append("PARTIAL_L=" + ",".join(map(str, pl)))
                if max(len(pr), len(pl)) > 1: info.append(f"ALLELES={max(len(pr), len(pl))}")
        elif vt == "REP":
            pos = max(start - 1, 1)
            anchor = fa.fetch(c, pos - 1, pos)
            if seq and not lower and len(seq) <= MAX_SEQ and end - pos + 1 <= MAX_SEQ:
                ref_seq, alt = fa.fetch(c, pos - 1, end), anchor + seq
                if len(seq) != ins_len:
                    n_size_from_seq += 1
                ins_len = len(seq)
                # a record that spells REF and ALT states their difference (VCF 4.2); the old -size convention
                # made truvari read every net-positive replacement as a deletion (M67, HG002 chr20 61386791:
                # REF 188 / ALT 609 written SVLEN=-187 could never match its INS truth)
                svlen = ins_len - size
            else:
                ref_seq, alt = anchor, "<REP>"
                svlen = -size                # symbolic: the replaced interval, INSLEN may be a lower bound
            info += [f"END={end}", f"SVLEN={svlen}", f"INSLEN={ins_len}"]
            if lower:
                info.append("LOWER_BOUND"); filt.append("LOWER_BOUND")
                pr, pl = _partial_lens(partial, c, start)
                if pr: info.append("PARTIAL_R=" + ",".join(map(str, pr)))
                if pl: info.append("PARTIAL_L=" + ",".join(map(str, pl)))
                if max(len(pr), len(pl)) > 1: info.append(f"ALLELES={max(len(pr), len(pl))}")
        elif vt == "BND":
            # single breakend (VCF 4.2 section 5.4.9): '.' stands for the unknown mate; the known novel tail is
            # written into ALT so the record carries the sequence evidence. One ALT per tail allele.
            pos = start
            ref_seq = fa.fetch(c, pos - 1, pos)
            side = "R" if r["type"] == "CLIP_R_ONLY" else "L"
            tails = own_tails(partial, r, side)     # the row's own known tail, never one picked by position
            if not tails and size > 0:
                n_untailed += 1                   # e.g. a table written before the haplotype-first series (size = clip median)
            tails = [t for t in tails if 0 < len(t) <= MAX_SEQ] or [""]     # an empty tail is not an allele
            alt = ",".join((ref_seq + t + ".") if side == "R" else ("." + t + ref_seq) for t in tails)
            info.append(f"ONE_SIDED={side}")
            if any(tails):
                info.append(f"PARTIAL_{side}=" + ",".join(str(len(t)) for t in tails))
            if len(tails) > 1:
                info.append(f"ALLELES={len(tails)}")
        elif vt == "DUP":
            # tandem duplication of [start, end] (reads leave after END and re-enter at START); POS = base before
            pos = max(start - 1, 1)
            ref_seq, alt = fa.fetch(c, pos - 1, pos), "<DUP:TANDEM>"
            info += [f"END={end}", f"SVLEN={size}"]
            if ins_len:
                info.append(f"INSLEN={ins_len}")
            m = re.search(r"copies seen: (.+)", status)
            if m:
                info.append("COPIES=" + ",".join(x.split("x")[0] for x in m.group(1).split(", ")))
        else:  # INV
            pos = max(start - 1, 1)
            ref_seq, alt = fa.fetch(c, pos - 1, pos), "<INV>"
            info += [f"END={end}", f"SVLEN={size}"]
            if "outer" in status:
                try:
                    o = status.split("outer")[1].split(",")[0].strip().split("-")
                    info.append(f"OUTER={int(o[0])},{int(o[1])}")
                except (IndexError, ValueError):
                    pass
            inner = r.get("inner") if "inner" in r else None
            if isinstance(inner, str) and "-" in inner:
                a_, b_ = inner.split("-")[:2]
                info.append(f"INNER={int(a_)},{int(b_)}")
        info += [f"SUPPORT={int(r.support)}"]
        for col, tag in (("support_l", "SUPPORT_L"), ("support_r", "SUPPORT_R"), ("spanning_reads", "SPANNING"), ("alt_reads", "ALT_READS")):
            if col in r and pd.notna(r[col]):
                info.append(f"{tag}={int(r[col])}")
        af = _f(r.get("af")) if "af" in r else None
        span = r.get("spanning_reads") if "spanning_reads" in r else None
        span_end = None
        if (span is None or (isinstance(span, float) and math.isnan(span))) and bam is not None:
            span = _spanning(bam, c, start if vt == "INS" else pos)
            info.append(f"SPANNING={span}")
            if vt in ("DEL", "REP", "DUP", "INV") and end > pos:
                span_end = _spanning(bam, c, end + 1)
                info.append(f"SPANNING_END={span_end}")
        if "hub" in r and pd.notna(r.get("hub")) and int(r.hub) > 0:
            info.append(f"HUB={int(r.hub)}")
            hp = r.get("hub_partners")
            if isinstance(hp, str) and hp:
                info.append("HUB_PARTNERS=" + _info_list(hp.replace(";", ",").split(",")))
        info += _event_info(r)
        sid = str(r.get("site_id", "")) if "site_id" in r and isinstance(r.get("site_id"), str) else ""
        allele = str(r.get("allele", "")) if "allele" in r and isinstance(r.get("allele"), str) else ""
        if af is None and span is not None and not (isinstance(span, float) and math.isnan(span)):
            # the allele's and the reference's reads counted at the same points (M120): the reference at POS for the
            # first point, at END for the second when the record has one (SPANNING_END), else at POS again
            own = _alt_observations(r, vt)
            alts = own
            if allele and sid in site_total:     # the site's reads at the points this row is read at
                alts = [site_total[sid][i] for i in _site_points(r, vt) if i < len(site_total[sid])]
            refs = [int(span), int(span if span_end is None else span_end)][:len(own)]
            af = _f(sum(own) / max(sum(alts) + sum(refs), 1))
        if allele and "/" in allele:
            k_, n_ = allele.split("/")
            info += [f"SITE_ALLELES={n_}", f"ALLELE={k_}"]
        if af is not None:
            info.append(f"AF={af}")
        for col, tag in (("id_median", "ID_MEDIAN"), ("id_min", "ID_MIN"), ("id_max", "ID_MAX")):
            v = _f(r.get(col), 4)
            if v is not None:
                info.append(f"{tag}={v}")
        if "partners" in r and isinstance(r.partners, str) and r.partners:
            info.append("PARTNER=" + _info_list(p.split(":")[0] for p in r.partners.split(";")))
            pid = _f(r.get("partner_identity"), 4) if "partner_identity" in r else None
            pev = r.get("partner_event") if "partner_event" in r else None
            if isinstance(pev, str) and pev:
                info.append(f"PARTNER_EVENT={_info_safe(pev)}")
            pm = r.get("partner_match") if "partner_match" in r else None
            if isinstance(pm, str) and pm:
                info.append("PARTNER_MATCH=" + _info_list(pm.split(",")))      # Number=2: identity, covered fraction
            if pid is not None:
                info.append(f"PARTNER_IDENTITY={pid}")
                fid = _f(r.get("partner_flank_identity"), 4) if "partner_flank_identity" in r else None
                if fid is not None:
                    info.append(f"PARTNER_FLANK_IDENTITY={fid}")
                cov = _f(r.get("partner_coverage"), 3) if "partner_coverage" in r else None
                if cov is not None:
                    info.append(f"PARTNER_COVERAGE={cov}")
                from .xcontig import partner_class
                pcl = partner_class(pid, fid, cov, homolog_identity, homolog_coverage)
                if pcl:
                    info.append(f"PARTNER_CLASS={pcl}")
                if pcl == "homolog":
                    filt.append("PARTNER_HOMOLOG")   # the partner is another organism's homologous region; extension was stopped
        if status:
            info.append("STATUS=" + _info_safe(status))
        if "reads" in r and isinstance(r.reads, str) and r.reads:
            info.append("READS=" + "|".join(_info_safe(x) for x in r.reads.replace(";", ",").split(",")[:5]))
        if "hap_group" in r and isinstance(r.hap_group, str) and r.hap_group:
            # membership IS the shared group label (M169): the members are the printed records carrying the same HAP,
            # resolved after the loop from the ids this exporter gives them. The table's `hap_members` column (table
            # positions at the graph's decision, stale after link_walks drops and renumbers rows) is not read.
            hg = _info_safe(r.hap_group)
            info.append(f"HAP={hg}")
            info.append(f"HAP_MEMBERS=@@{hg}@@")
        if "reads" in r and isinstance(r.reads, str) and r.reads and bam is not None:
            # the audit's `one_strand` evidence (2026-10-03): strands of the row's listed reads at POS
            st_ = _strands(bam, c, pos, [n for n in r.reads.replace(";", ",").split(",") if n],
                           ends=[end] if vt in ("DEL", "REP", "INV", "DUP") and end > pos else None)
            if st_ is not None and sum(st_):
                info.append(f"STRANDS={st_[0]},{st_[1]}")
        info += _junction_evidence(r)
        info += _graph_info(r)
        if "refine_status" in r and isinstance(r.refine_status, str) and r.refine_status and r.refine_status != "not_applicable":
            if isinstance(r.get("refine_read"), str) and r.refine_read:
                info.append("REFINE_READ=" + _info_list(r.refine_read.replace(";", ",").split(",")))
            if r.refine_status == "unique":
                info.append("PRECISE")
            else:
                info.append("REFINE_STATUS=" + _info_safe(r.refine_status))
            if r.refine_status not in _REFINE_PRINTED and r.refine_status not in _REFINE_DROPPED:
                filt.append("REFINE_UNKNOWN")       # M13: an unhandled verdict is never a silent PASS
            if r.refine_status == "inconsistent":
                filt.append("REFINE_INCONSISTENT")
                try:
                    info.append(f"REFINE_POS={int(float(r.refine_start))},{int(float(r.refine_end))}")
                except (ValueError, TypeError, AttributeError):
                    pass
            if isinstance(r.get("refine_alt_contigs"), str) and r.refine_alt_contigs:
                info.append("ALT_CONTIGS=" + _info_list(r.refine_alt_contigs.replace(";", ",").split(",")))
            ja = r.get("junction_asym")
            if ja not in (None, "") and not (isinstance(ja, float) and math.isnan(ja)):
                info.append(f"JUNCTION_ASYM={int(float(ja))}")
            hom = r.get("homlen")
            if hom not in (None, "") and not (isinstance(hom, float) and math.isnan(hom)):
                info.append(f"HOMLEN={int(float(hom))}")
            arr = r.get("array")
            if isinstance(arr, str) and arr:
                info.append("ARRAY=" + _info_safe(arr))
            try:
                os_, oe_ = int(r.orig_start), int(r.orig_end)
                if (os_, oe_) != (int(r.start), int(r.end)):
                    info.append(f"ORIG_POS={os_},{oe_}")
            except (ValueError, TypeError, AttributeError):
                pass
        idm = _f(r.get("id_median"), 4)
        if platform.active().error_credit:
            # the relatedness reading: the supporting reads' identity without their own predicted error (EST_ID_MEDIAN);
            # without a BAM or a listed read found, ID_MEDIAN (a noise value) stays the bar's value
            est_ = (_est_id_median(bam, c, pos, [n for n in r.reads.replace(";", ",").split(",") if n],
                                   ends=[end] if vt in ("DEL", "REP", "INV", "DUP") and end > pos else None)
                    if "reads" in r and isinstance(r.reads, str) and r.reads else None)
            if est_ is not None:
                idm = round(est_, 4)
                info.append(f"EST_ID_MEDIAN={idm}")
        if idm is not None and idm < 0.995:
            filt.append("LOW_IDENTITY")
            if not include_low_identity:
                continue
        # closure tier of a resolved insertion (report layer only). An overlap closure shows that two walks can be
        # joined; whether reads hold the joined sequence where they met is the count of reads crossing the meeting
        # window (`closure_reads`, M147, 2026-10-09: finddel extend counts them from the reads that polish the allele,
        # big-events from the bridged alleles' own reads). Fewer than min_support crossing reads, or none counted ->
        # WEAK_CLOSURE. Until 2026-10-09 the flag was OVERLAP < 1,000 bp (shuai 2026-09-17), and OVERLAP is fixed by
        # where single-read walk steps end at the round the walks first touch: 543_C INS_6 was PASS with 1,514 bp and
        # WEAK_CLOSURE with 421 bp for one haplotype polished by the same 155 reads. OVERLAP stays as information.
        if vt in ("INS", "REP") and not lower:
            method, ov, dangle = _closure(status, str(r["type"]), vt)
            if method:
                info.append(f"CLOSURE={method}")
            if method == "reentry_self":
                m = re.search(r"crossed by (\d+) reads?", status or "")
                if m:
                    info.append(f"CROSSED={m.group(1)}")
            if ov is not None:
                info.append(f"OVERLAP={ov}")
                if dangle:
                    info.append(f"DANGLE={dangle}")
                cr = r.get("closure_reads")
                try:
                    cr = None if cr in (None, "") or (isinstance(cr, float) and math.isnan(cr)) else int(float(cr))
                except (TypeError, ValueError):
                    cr = None
                if cr is not None:
                    info.append(f"CLOSURE_READS={cr}")
                if cr is None or cr < min_support:
                    filt.append("WEAK_CLOSURE")
        # cross-sample recruitment (part C5, 2026-10-09): the walk used other samples' reads (information only; those
        # reads never voted - every census, the polish and CLOSURE_READS count this sample's reads)
        xs_ = r.get("cross_sample")
        if isinstance(xs_, str) and xs_ and xs_ != "nan":
            info.append("CROSS_SAMPLE=" + _info_list(xs_.split(",")))
            n_xs += 1
        n += 1
        rec_id = f"{naming.ID_PREFIX}{vt}_{n}" + (f"_a{allele.split('/')[0]}" if allele and "/" in allele else "")
        id_of_row[int(i)] = rec_id
        # large DEL: the depth inside the interval is REPORTED next to what a deletion of this allele fraction would
        # leave (1 - AF). shuai (2026-09-17): information only - no reclassification, no threshold; the reader judges
        # (susan 108_C 138525-2471523, 2.33 Mb at AF 0.39, sits at 0.89 of the flank depth: a junction between two
        # distant loci, not a loss of sequence).
        if vt == "DEL" and bam is not None and (end - pos) >= depth_check_min:
            ratio, d_in, d_fl = _interval_depth_ratio(bam, c, pos + 1, end, lengths[c])
            if ratio is not None:
                info.append(f"DEPTH_RATIO={ratio:.3f}")
                if af is not None:
                    info.append(f"EXPECTED_DEPTH_RATIO={max(0.0, 1 - float(af)):.3f}")
        # is the element also a circle? (finddel/circle.py): the deleted / duplicated interval, or the complete insert
        # with the host flanks of its carrier haplotype; LOWER_BOUND, BND and INV are not tested
        if circle is not None:
            from .circle import element
            el = element(vt, c, start, end, None if lower else seq, fa, circle.reach)
            if el:
                circ_items.append((len(lines), el[0], c, el[1], el[2], el[3], (start, end)))
        if has_tandem:
            tand = [x for x in _cell(r, "tandem_repeat").split(",") if x]
        else:
            tand = annotate(ref_cache.seq(c), [pos] + ([end] if vt in ("DEL", "REP", "DUP", "INV") and end > pos else []))
        if tand:
            info.append("TANDEM_REPEAT=" + _info_list(tand))
        # copy-number change of the array? (tandem_classes, after the loop: one TRF run per contig for the ALT side)
        ev = None
        if not lower:
            if vt == "DEL" and not alt.startswith("<"):    # a symbolic (> MAX_SEQ) deletion is untested
                ev = (pos, end - pos, "")
            elif vt == "INS" and not alt.startswith("<"):
                ev = (pos, 0, alt[1:])
            elif vt == "REP" and not alt.startswith("<"):
                ev = (pos, len(ref_seq) - 1, alt[1:])
            elif vt == "DUP" and end - start + 1 <= MAX_SEQ:
                ev = (end, 0, fa.fetch(c, start - 1, end))
        if ev is not None:
            idm = r.get("id_median") if "id_median" in r else None
            tr_items.setdefault(c, []).append((len(lines), ev + (float(idm) if idm is not None and pd.notna(idm) else 1.0,)))
        elif tand:
            info.append("TR_CLASS=untested")
        lines.append("\t".join([c, str(pos), rec_id, ref_seq, alt, ".", ";".join(filt) if filt else "PASS", ";".join(info), "GT", "./."]))
    # HAP_MEMBERS: the ids of the OTHER printed records of the same HAP group (M169)
    of_group: dict = {}
    for l in lines:
        m = re.search(r"HAP_MEMBERS=@@([^@;]*)@@", l)
        if m:
            of_group.setdefault(m.group(1), []).append(l.split("\t", 3)[2])

    def _members(l):
        rid = l.split("\t", 3)[2]
        return re.sub(r"HAP_MEMBERS=@@([^@;]*)@@",
                      lambda m: "HAP_MEMBERS=" + (",".join(x for x in of_group[m.group(1)] if x != rid) or "."), l)
    lines = [_members(l) for l in lines]
    n_trc = {}
    from .tandem import tandem_classes
    for c, items in tr_items.items():
        for (k, _), res in zip(items, tandem_classes(ref_cache.seq(c), [e for _, e in items])):
            if res is None:
                continue
            f_ = lines[k].split("\t")
            f_[7] += ";TR_CLASS=" + res.fmt()
            lines[k] = "\t".join(f_)
            n_trc[res.cls] = n_trc.get(res.cls, 0) + 1
    if n_trc:
        print("[finddel vcf] tandem-repeat class: " + ", ".join(f"{k} {v}" for k, v in sorted(n_trc.items())), file=sys.stderr)
    if circle is not None:
        # every element of the VCF tested together: a read counts for the element it fits best (circle.test_many)
        for k, res in circle.test_many(circ_items).items():
            f_ = lines[k].split("\t")
            f_[7] = ";".join([f_[7]] + res.info())
            lines[k] = "\t".join(f_)
            n_circ[res.status] = n_circ.get(res.status, 0) + 1
        print("[finddel vcf] circle test: " + (", ".join(f"{k} {v}" for k, v in sorted(n_circ.items())) or "no record tested"), file=sys.stderr)
    if n_size_from_seq:
        print(f"[finddel vcf] {n_size_from_seq} record(s) whose ALT sequence is not the length the row claimed; "
              f"SVLEN follows the sequence", file=sys.stderr)
    if n_untailed:
        print(f"[finddel vcf] WARNING: {n_untailed} one-sided record(s) claim a known tail (size) that no PARTIAL record of "
              f"their own reads holds at their junction: written without tail sequence (a table older than its "
              f"producer contract, or an exported FASTA not passed with --ins-fasta)", file=sys.stderr)
    if n_repeat or n_mixed or n_graph or n_shared or n_dissolved:
        print(f"[finddel vcf] dropped {n_repeat} repeat, {n_mixed} mixed (one junction in a repeat), "
              f"{n_graph} graph_unsupported / graph_duplicate (no chosen walk of the junction graph; `explained` of pre-graph tables), {n_shared} shared_segment "
              f"(reads of another genome sharing a repeat copy and its flank), {n_partial_ops} partial_operations "
              f"(operations of a spanning net claim, M67) and {n_dissolved} dissolved "
              f"(one-sided rows without a novel tail of their own: the clipped bases are reference flank, M13) rows judged by finddel refine", file=sys.stderr)
    if skipped:
        print(f"[finddel vcf] skipped {len(skipped)} candidate rows with unusable coordinates:", file=sys.stderr)
        for msg in skipped[:10]:
            print(f"  {msg}", file=sys.stderr)
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more", file=sys.stderr)
    if n_xs:
        # the header line only when a record carries the field: a run without cross-sample sources is byte-identical
        hdr.insert(next((k for k, h in enumerate(hdr) if h.startswith("##FORMAT")), len(hdr)),
                   '##INFO=<ID=CROSS_SAMPLE,Number=4,Type=Integer,Description="Other samples\' reads contributed to this '
                   'record (finddel extend --pool-sources / --foreign-hits): the walk used them, or they decided polish columns '
                   'no own read covers, or crossed the walks\' meeting window. Fields: those reads, their samples, '
                   'this sample\'s own reads crossing the walks\' meeting window (an overlap closure) or the weakest junction\'s '
                   'own carrier depth (otherwise), and other samples\' reads crossing the meeting window (. without one). '
                   'Information only: foreign reads extend a walk, count as closure reads (CLOSURE_READS = own + foreign '
                   'crossing) and vote in the polish only at columns no own read covers; no census counts them">')
    lines = _sort_lines(lines, fa.references)
    with open(out_path, "w") as out:
        out.write("\n".join(hdr) + "\n")
        out.write("#" + "\t".join(["CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT", sample]) + "\n")
        out.write("\n".join(lines) + ("\n" if lines else ""))
    # the tandem repeats of every contig with a record, as GFF3 beside the VCF (for Geneious / IGV; shuai
    # 2026-09-30): the same detector, each feature naming the records at it
    import time
    from .tandem import write_gff
    t0 = time.time()
    recs = []
    for ln in lines:
        f_ = ln.split("\t")
        kv = dict(x.split("=", 1) for x in f_[7].split(";") if "=" in x)
        tr = [x for x in kv.get("TANDEM_REPEAT", "").split(",") if x]
        recs.append((f_[0], f_[2], int(f_[1]), int(kv.get("END", f_[1])), tr))
    gff = tandem_gff_path(out_path)
    nf = write_gff(gff, fa, recs)
    print(f"[finddel vcf] {nf} tandem repeat(s) of {len({r[0] for r in recs})} contig(s) -> {gff} "
          f"({time.time() - t0:.1f}s)", file=sys.stderr)
    return n


def _sort_lines(lines: list, references) -> list:
    """The file order of the records (M167): the reference's contig order, then the POS each record is WRITTEN at,
    then SVTYPE and the record number (a deterministic tie-break). The table is sorted by `start`, but a DEL / REP /
    DUP / INV is written at its anchor base start - 1 while an INS / BND at the same start is written at start, so a
    BND listed before a DEL of the same start came out at POS S followed by POS S - 1 (stress_circle s1 422122 /
    422121) and `tabix` / `bcftools index` refused the file ("Unsorted positions"). Sorting the written lines, after
    every pass that patches them by index (TR_CLASS, the circle test), is the one place where the written POS exists."""
    order = {c: k for k, c in enumerate(references)}

    def key(line):
        f = line.split("\t", 8)
        m = re.search(r"SVTYPE=([A-Z]+)", f[7])
        n = re.search(r"_(\d+)(?:_a\d+)?$", f[2])
        return (order.get(f[0], len(order)), f[0], int(f[1]), m.group(1) if m else "", int(n.group(1)) if n else 0, f[2])
    return sorted(lines, key=key)


def tandem_gff_path(vcf_path: str) -> str:
    """<name>.finddel.vcf -> <name>.finddel.tandem.gff3 (beside the VCF)."""
    return re.sub(r"\.vcf(\.gz)?$", "", vcf_path) + ".tandem.gff3"
