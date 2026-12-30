"""Alternative-allele contigs: resolve breakpoints whose reads continue on another contig.

Assemblers often output the minor arrangement of a locus (an inversion, an insertion allele, a deletion allele)
as a separate contig. Reads carrying it map there, and the main contig keeps only a few junction reads whose
SA segments (or clipped tails) point to that partner contig. Instead of aligning all contigs against each
other, we align only the partner of each such breakpoint back onto a window of the main contig and read the
structural difference off the alignment chain (shuai, 2026-09-15). All coordinates 0-based.

Steps: links (from SPLIT_XCTG clusters and from clipped tails that map to other contigs) -> per link: partner
sequence (whole contig if <= 200 kb, else a window) aligned to main[P - W, P + W] with minimap2 asm20 ->
orientation normalised -> same-strain anchors on both sides of P (>= 1 kb, >= 99% identity) -> chain
interpretation (INV / DEL / INS / REP) -> per-event de-duplication -> support and allele fraction.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Optional

import mappy
import pandas as pd


def _present_cols(path, cols):
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
    return [c for c in cols if c in header]
import pysam

RC = str.maketrans("ACGT", "TGCA")


@dataclass
class Link:
    contig: str
    pos: int
    partner: str
    q: Optional[int]
    reads: set = field(default_factory=set)
    source: str = "SA"


def links_from_candidates(cand: pd.DataFrame) -> list[Link]:
    """XCTG_LINK rows -> Link objects (one per breakpoint x partner, top partners only)."""
    out = []
    for i, r in cand[cand["type"] == "XCTG_LINK"].iterrows():
        P = int(round((int(r.start) + int(r.end)) / 2))
        for item in str(r.partners).split(";"):
            f = item.rsplit(":", 2)
            if len(f) == 3:
                D, Q, n = f[0], int(f[1]), f[2]
            elif len(f) == 2:
                D, Q = f[0], None
            else:
                continue
            out.append(Link(r.contig, P, D, Q, set(str(r.reads).split(",")), "SA"))
    return out


def links_from_tails(cand: pd.DataFrame, signals_tsv: str, ref_idx: mappy.Aligner, min_support: int = 2,
                     window: int = 300, min_tail: int = 300, min_match: int = 300) -> list[Link]:
    """One-sided clip clusters whose tails map to another contig -> links. Reads the signals TSV in chunks."""
    from .signals import CLIP_L, CLIP_R
    rows = cand[cand["type"].isin(["CLIP_R_ONLY", "CLIP_L_ONLY", "INS_PAIR", "REP_PAIR"]) & (cand.edge == 0)]
    if not len(rows):
        return []
    sites = {}
    for i, r in rows.iterrows():
        if r["type"] in ("CLIP_R_ONLY", "INS_PAIR", "REP_PAIR"):
            sites.setdefault(r.contig, []).append((int(r.start), CLIP_R))
        if r["type"] in ("CLIP_L_ONLY", "INS_PAIR", "REP_PAIR"):
            sites.setdefault(r.contig, []).append((int(r.end) if r["type"] != "CLIP_L_ONLY" else int(r.start), CLIP_L))
    hits = collections.defaultdict(lambda: collections.defaultdict(set))  # (C, P) -> D -> reads
    qpos = collections.defaultdict(list)
    for chunk in pd.read_csv(signals_tsv, sep="\t", usecols=_present_cols(signals_tsv, ["contig", "pos", "kind", "size", "read_id", "clip_seq"]),
                             dtype={"contig": str, "kind": str, "read_id": str, "clip_seq": str}, chunksize=200000):
        chunk = chunk[chunk.kind.isin([CLIP_L, CLIP_R]) & chunk.contig.isin(sites) & (chunk["size"] >= min_tail)]
        for row in chunk.itertuples(index=False):
            if not isinstance(row.clip_seq, str):
                continue
            for P, kind in sites[row.contig]:
                if kind != row.kind or abs(row.pos - P) > window:
                    continue
                for h in ref_idx.map(row.clip_seq):
                    if h.ctg != row.contig and h.mlen >= min_match:
                        hits[(row.contig, P)][h.ctg].add(row.read_id); qpos[(row.contig, P, h.ctg)].append(h.r_st)
                        break
                break
    out = []
    for (C, P), d in hits.items():
        reads_all = set().union(*d.values())
        if len(reads_all) < min_support:
            continue
        for D, rs in sorted(d.items(), key=lambda kv: -len(kv[1]))[:3]:
            qs = sorted(qpos[(C, P, D)]); out.append(Link(C, P, D, qs[len(qs) // 2] if qs else None, rs, "tail"))
    return out


def _split_hit(h, lo: int, qlen: int, big: int = 50) -> list[dict]:
    """Split one minimap2 hit into blocks at insertions/deletions >= big bp (asm presets chain through kb-scale
    gaps as one alignment). Block identity ~ hit identity computed without the large gaps."""
    cig = h.cigar or []
    gap_bases = sum(n for n, op in cig if op in (1, 2) and n >= big)
    small_err = max(h.NM - gap_bases, 0) if hasattr(h, "NM") else int((1 - h.mlen / max(h.blen, 1)) * h.blen)
    cols = max(h.blen - gap_bases, 1); ident = max(0.0, 1 - small_err / cols)
    # walk the CIGAR in the orientation minimap2 reports (query forward for +, reversed for -)
    blocks = []; q = h.q_st if h.strand == 1 else h.q_en; r = h.r_st
    q_step = 1 if h.strand == 1 else -1
    cur_q0, cur_r0 = q, r
    def close(q_end, r_end):
        qa, qb = sorted((cur_q0, q_end)); 
        if r_end - cur_r0 >= 200:
            blocks.append(dict(q_st=qa, q_en=qb, r_st=cur_r0 + lo, r_en=r_end + lo, strand=h.strand, ident=ident, mapq=h.mapq))
    for n, op in cig:
        if op in (1, 2) and n >= big:
            close(q, r)
            if op == 1: q += n * q_step
            else: r += n
            cur_q0, cur_r0 = q, r
        else:
            if op in (0, 7, 8): q += n * q_step; r += n
            elif op == 1: q += n * q_step
            elif op == 2: r += n
    close(q, r)
    if not blocks:
        blocks.append(dict(q_st=h.q_st, q_en=h.q_en, r_st=h.r_st + lo, r_en=h.r_en + lo, strand=h.strand, ident=ident, mapq=h.mapq))
    return blocks


class PartnerResolver:
    def __init__(self, ref_fasta: str, bam_path: Optional[str] = None, window: int = 50000, max_partner: int = 200000,
                 min_identity: float = 0.995):
        self.min_identity = min_identity
        self.fa = pysam.FastaFile(ref_fasta)
        self.clen = dict(zip(self.fa.references, self.fa.lengths))
        self.bam = pysam.AlignmentFile(bam_path, "rb") if bam_path else None
        self.W = window; self.max_partner = max_partner

    def align(self, C: str, P: int, D: str):
        lo, hi = max(0, P - self.W), min(self.clen[C], P + self.W)
        target = self.fa.fetch(C, lo, hi)
        if self.clen[D] <= self.max_partner:
            query = self.fa.fetch(D)
        else:
            # locate the partner window by mapping the main window onto D
            probe = mappy.Aligner(seq=self.fa.fetch(D), preset="asm20")
            best = max(probe.map(target), key=lambda h: h.mlen, default=None)
            if best is None:
                return None, None
            q0 = max(0, best.r_st - self.W); q1 = min(self.clen[D], best.r_en + self.W)
            query = self.fa.fetch(D, q0, q1)
        al = mappy.Aligner(seq=target, preset="asm20")
        hits = [h for h in al.map(query) if h.mlen >= 500]
        if not hits:
            return None, None
        if sum(h.blen for h in hits if h.strand == -1) > sum(h.blen for h in hits if h.strand == 1):
            query = query.translate(RC)[::-1]
            hits = [h for h in al.map(query) if h.mlen >= 500]
        blocks = sorted([b for h in hits for b in _split_hit(h, lo, len(query))], key=lambda b: b["q_st"])
        return blocks, query

    @staticmethod
    def anchored(blocks, pos, flank=1000, min_id=0.99, min_mapq=20):
        """Is the partner pinned to this locus on both sides of `pos`?

        An anchor must be long, accurate AND uniquely placed. Length and identity alone are satisfied by a single
        copy of a multi-copy mobile element: 2678_C carries six 100 %-identical copies of a 1,298 bp integrative
        element, and a partner contig sharing nothing with it but two of those copies was anchored on them and
        yielded a 17,850 bp "deletion" that is only the spacing of two copies (shuai, 2026-09-21). A block the
        aligner reports with MAPQ < min_mapq is one copy of a repeat: minimap2 itself declares the placement
        arbitrary, so the block says nothing about where the partner belongs. Same rule as 2026-09-18 for a read's
        SA segments, applied to the contig-to-contig alignment."""
        def ok(b):
            return b["strand"] == 1 and b["r_en"] - b["r_st"] >= flank and b["ident"] >= min_id and b.get("mapq", 60) >= min_mapq
        left = any(ok(b) and b["r_st"] < pos - flank for b in blocks)
        right = any(ok(b) and b["r_en"] > pos + flank for b in blocks)
        return left and right

    def events(self, blocks, query, C: str, P: int, near: int = 20000) -> list[dict]:
        """Interpret the block chain; events must lie near the triggering breakpoint and be anchored on both sides."""
        ev = []
        plus = [b for b in blocks if b["strand"] == 1]
        for b in blocks:
            if b["strand"] == -1:
                prev = max((x for x in plus if x["q_st"] < b["q_st"]), key=lambda x: x["q_st"], default=None)
                nxt = min((x for x in plus if x["q_st"] > b["q_st"]), key=lambda x: x["q_st"], default=None)
                if prev and nxt:
                    ev.append(dict(type="INV", start=b["r_st"] + 1, end=b["r_en"], size=b["r_en"] - b["r_st"], ins_size=0,
                                   outer_start=prev["r_en"], outer_end=nxt["r_st"] + 1, seq=None, q_lo=b["q_st"], q_hi=b["q_en"]))
        for b1, b2 in zip(plus, plus[1:]):
            if any(b["strand"] == -1 and b1["q_st"] < b["q_st"] < b2["q_st"] for b in blocks):
                continue
            rgap = b2["r_st"] - b1["r_en"]; qgap = b2["q_st"] - b1["q_en"]
            if rgap >= 50 and qgap < 50:
                ev.append(dict(type="DEL", start=b1["r_en"] + 1, end=b2["r_st"], size=rgap, ins_size=0, seq=None,
                               q_lo=b1["q_en"] - 300, q_hi=b2["q_st"] + 300, junction=True))
            elif qgap >= 50 and rgap < 50:
                ev.append(dict(type="INS", start=b1["r_en"], end=b1["r_en"], size=qgap, ins_size=qgap, seq=query[b1["q_en"]:b2["q_st"]],
                               q_lo=b1["q_en"], q_hi=b2["q_st"]))
            elif rgap >= 50 and qgap >= 50:
                ev.append(dict(type="REP", start=b1["r_en"] + 1, end=b2["r_st"], size=rgap, ins_size=qgap, seq=query[b1["q_en"]:b2["q_st"]],
                               q_lo=b1["q_en"], q_hi=b2["q_st"]))
        out = []
        for e in ev:
            if min(abs(e["start"] - P), abs(e["end"] - P)) > near:
                continue
            a = e.get("outer_start", e["start"]); b = e.get("outer_end", e["end"])
            if self.anchored(blocks, a) or self.anchored(blocks, b):
                # how much of a real alternative allele is the partner? (shuai, 2026-09-17) A true alternative-allele
                # contig matches this contig at >= 99 % all around the event; a partner at 60-70 % is the homologous
                # region of another organism and the "event" is a cross-species alignment.
                flank = [x for x in blocks if x["strand"] == 1 and (x["r_en"] <= a + 100 or x["r_st"] >= b - 100)
                         and min(abs(x["r_en"] - a), abs(x["r_st"] - b)) <= 2000]
                nearby = [x for x in plus if x["r_en"] >= a - near and x["r_st"] <= b + near]
                e["flank_identity"] = round(min(x["ident"] for x in flank), 4) if flank else None
                tot = sum(x["r_en"] - x["r_st"] for x in nearby)
                e["partner_identity"] = round(sum(x["ident"] * (x["r_en"] - x["r_st"]) for x in nearby) / tot, 4) if tot else None
                # coverage: how much of the FLANKS of the event (up to `near` on each side, the event interval itself
                # excluded - a partner cannot cover the segment it lacks) the partner actually aligns to. Divergent
                # stretches of a homolog produce no blocks at all (asm20 stops at ~20 % divergence), so identity over
                # the aligned blocks alone stays high; the unaligned remainder shows up here. The denominator is the
                # flank window or, for a partner shorter than that, the partner's own non-event length.
                flanks = [(a - near, a), (b, b + near)]
                covered = sum(max(0, min(x["r_en"], hi) - max(x["r_st"], lo)) for x in nearby for lo, hi in flanks)
                denom = min(sum(hi - lo for lo, hi in flanks), max(len(query) - int(e.get("ins_size") or 0), 1))
                e["partner_coverage"] = round(min(covered / denom, 1.0), 3) if denom > 0 else None
                out.append(e)
        return out

    def alt_reads(self, D: str, q_lo: int, q_hi: int, junction: bool = False) -> int:
        """Primary reads on the partner contig supporting the alternative arrangement. With junction=True (the
        default use): reads spanning the interval [q_lo, q_hi] around the alt junction, which is directly comparable
        to the reads spanning the breakpoint on the main contig, so AF = alt / (alt + main)."""
        if self.bam is None:
            return 0
        q_lo = max(0, q_lo); q_hi = min(self.clen[D], q_hi)
        if q_hi <= q_lo:
            return 0
        from .signals import alignment_ok
        n = 0
        for a in self.bam.fetch(D, q_lo, q_hi):
            if not alignment_ok(a, min_identity=self.min_identity):
                continue
            if junction:
                if a.reference_start <= q_lo and a.reference_end >= q_hi:
                    n += 1
            elif min(a.reference_end, q_hi) - max(a.reference_start, q_lo) >= 300:
                n += 1
        return n

    def spanning(self, C: str, P: int, flank: int = 300) -> int:
        if self.bam is None:
            return 0
        from .signals import alignment_ok
        n = 0
        for a in self.bam.fetch(C, max(0, P - flank), P + flank):
            if not alignment_ok(a, min_identity=self.min_identity):
                continue
            if a.reference_start <= P - flank and a.reference_end >= P + flank:
                n += 1
        return n


def partner_class(identity, flank_identity, coverage, min_identity: float = 0.95, min_coverage: float = 0.5):
    """Is the partner contig an alternative allele of THIS genome or another organism's homologous region?
    'allele' when it matches at >= min_identity overall and at both flanks and aligns to >= min_coverage of the
    event flanks; 'homolog' otherwise; None when nothing was measured (shuai, 2026-09-17: a homolog partner means
    the reads leaving here belong to another species, so extension must stop)."""
    vals = [v for v in (identity, flank_identity, coverage) if v is not None and v == v]
    if not vals:
        return None
    ok = (identity is None or identity != identity or identity >= min_identity) and \
         (flank_identity is None or flank_identity != flank_identity or flank_identity >= min_identity) and \
         (coverage is None or coverage != coverage or coverage >= min_coverage)
    return "allele" if ok else "homolog"


def resolve(cand: pd.DataFrame, links: list[Link], ref_fasta: str, bam_path: Optional[str], log=print,
            merge_dist: int = 500, fasta_out: Optional[str] = None) -> pd.DataFrame:
    """Run the targeted alignments for all links; attach the partner's event to the read-based rows at the same site
    (INS_PAIR / REP_PAIR / DEL / INS: partners, partner_identity, partner_coverage, partner_event). Coordinates are
    those of the linking contig (a DEL row = the partner lacks this segment; an INS row = the partner carries the
    extra sequence). The partner insert sequences go to <fasta_out>.partner.fa for comparison with the
    read-assembled insert.

    A partner event that no read-based row shows is NOT called. Such a row used to be appended with the link's own
    reads as its support (`support=len(lk.reads), support_r=0`), but `lk.reads` clip at the LINK position while the
    row's coordinates come from the block chain anywhere within `events(near=20000)` of it: the row asserted read
    evidence for breakpoints at which no read was ever seen. At susan 2678_C a link at 916045 produced
    `DEL 910523-928372` whose two "supporting" reads sit 5.5 kb and 12.3 kb from the two reported breakpoints
    (shuai, 2026-09-21). The number cannot be repaired - the reads of the alternative arrangement are on the
    partner contig, which is what `alt_reads` counts, and the main contig has no reads at those breakpoints at
    all, which is exactly why no read-based row exists there. So the partner corroborates, it does not call."""
    if not links:
        return cand
    res = PartnerResolver(ref_fasta, bam_path)
    found = {}  # (C, type, start//merge, end//merge) -> row
    n_aligned = 0
    for lk in links:
        if lk.partner not in res.clen or lk.contig not in res.clen:
            continue
        # the call is expressed in the coordinates of the contig whose reads produced the link (the contig being
        # analysed); the partner is the coordinate system of the alternative arrangement, never of the call
        # (shuai, 2026-09-17: rows on partner contigs are not wanted in a contig's VCF). Until then the event was
        # placed on whichever contig had more reads spanning its junction, which put 58 of 208 records of the
        # 2678_C run on 505_L / 34285_L / 4501_L / ...
        blocks, query = res.align(lk.contig, lk.pos, lk.partner)
        n_aligned += 1
        if not blocks or not res.anchored(blocks, lk.pos):
            continue
        for e in res.events(blocks, query, lk.contig, lk.pos):
            key = (lk.contig, e["type"], e["start"] // merge_dist, e["end"] // merge_dist)
            row = found.get(key)
            if row is None:
                # reads on the partner inside the alt-specific region: for INV the inverted block, for INS the inserted
                # segment; approximated by mapping the event's partner coordinates through the same blocks
                alt_n = 0
                if res.bam is not None and "q_lo" in e and res.clen[lk.partner] <= res.max_partner:
                    # query coordinates refer to the (possibly reverse-complemented) partner sequence; map back
                    q_lo, q_hi = e["q_lo"], e["q_hi"]
                    if query != res.fa.fetch(lk.partner):
                        L = res.clen[lk.partner]; q_lo, q_hi = L - q_hi, L - q_lo
                    alt_n = res.alt_reads(lk.partner, q_lo - 300, q_lo + 300, junction=True)
                span = res.spanning(lk.contig, lk.pos)
                row = dict(contig=lk.contig, start=int(e["start"]), end=int(e["end"]), type=e["type"], size=int(e["size"]),
                           ins_size=int(e["ins_size"]), support=len(lk.reads), support_l=len(lk.reads), support_r=0, edge=0,
                           id_median=None, id_min=None, id_max=None, partners=lk.partner, reads=",".join(sorted(lk.reads)[:5]),
                           status=f"via alternative contig {lk.partner}" + (f", outer {e['outer_start']}-{e['outer_end']}" if "outer_start" in e else ""),
                           alt_reads=alt_n, spanning_reads=span,
                           partner_identity=e.get("partner_identity"), partner_flank_identity=e.get("flank_identity"),
                           partner_coverage=e.get("partner_coverage"),
                           # AF: alternative-arrangement reads over all reads of this strain at the locus. Junction reads
                           # on the main contig are carriers too, so they are removed from the spanning count rather than
                           # added to the alt count (they are the same molecules that produced alt_n on the partner).
                           af=round((alt_n if alt_n else len(lk.reads)) / max((alt_n if alt_n else len(lk.reads)) + span, 1), 3),
                           alt_seq=e["seq"] if e["seq"] and len(e["seq"]) <= 200000 else None)
                found[key] = row
                log(f"  XCTG {lk.contig}:{lk.pos} via {lk.partner}: {e['type']} {e['start']}-{e['end']} size={e['size']} ins={e['ins_size']} reads={len(lk.reads)} alt_reads={alt_n} span={span}")
            else:
                row["support"] = len(set(row["reads"].split(",")) | lk.reads); row["reads"] = ",".join(sorted(set(row["reads"].split(",")) | lk.reads)[:5])
                if lk.partner not in row["partners"]:
                    row["partners"] += ";" + lk.partner
                # several partners for one event: the best one decides whether it is an allele or a homolog
                for k, ek in (("partner_identity", "partner_identity"), ("partner_flank_identity", "flank_identity"), ("partner_coverage", "partner_coverage")):
                    v = e.get(ek)
                    if v is not None and (row.get(k) is None or v > row[k]):
                        row[k] = v
    log(f"  xcontig: {len(links)} links, {n_aligned} targeted alignments, {len(found)} distinct SVs via alternative contigs")
    if not found:
        return cand
    cand = cand.copy()
    for col in ("status", "alt_reads", "spanning_reads", "af", "partner_identity", "partner_flank_identity", "partner_coverage"):
        if col not in cand.columns:
            cand[col] = None
    # the inserted sequence of an INS / REP read off a true alternative-allele contig is already assembled: it goes
    # to the insertion FASTA and becomes the VCF ALT without any extension (shuai, 2026-09-17)
    # partner insert sequences go to their own FASTA (<bridge>.partner.fa): they are evidence to compare the
    # read-assembled insert against, never the ALT of a read-based row (shuai, 2026-09-17)
    fa = open(fasta_out + ".partner.fa", "a") if fasta_out else None
    for col in ("partner_event", "partner_class"):
        if col not in cand.columns:
            cand[col] = None
    n_row, n_pair, n_uncalled = 0, 0, 0
    for row in found.values():
        alt_seq = row.pop("alt_seq", None)
        pev = f"{row['type']}:{row['ins_size'] if row['type'] == 'INS' else row['size']}" + (f"+{row['ins_size']}" if row["type"] == "REP" else "")
        row["partner_event"] = pev
        row["partner_class"] = partner_class(row.get("partner_identity"), row.get("partner_flank_identity"), row.get("partner_coverage"))
        if fa is not None and alt_seq and row["type"] in ("INS", "REP"):
            fa.write(f">{row['contig']}:{row['start']}-{row['end']} {row['type']} ins_size={len(alt_seq)} reads={row['support']} "
                     f"by=alt_contig partner={row['partners']} partner_identity={row.get('partner_identity')} partner_coverage={row.get('partner_coverage')}\n{alt_seq}\n")
        same_types = {"DEL": ["DEL", "BIG_CIGAR_DEL", "BIG_SPLIT_DEL"], "INS": ["INS", "BIG_CIGAR_INS", "BIG_SPLIT_INS"]}.get(row["type"], [row["type"]])
        md = 1500 if row["type"] == "INV" else merge_dist   # inversions: inner block vs inverted-repeat edges
        same = cand[cand["type"].isin(same_types) & (cand.contig == row["contig"]) &
                    ((cand.start - row["start"]).abs() <= md) & ((cand.end - row["end"]).abs() <= md)]
        # pair rows (INS_PAIR / REP_PAIR) at the same site are KEPT and extended by finddel extend; the partner event
        # is attached to them as evidence (shuai, 2026-09-17: the alternative contig corroborates, it does not call)
        pair_type = {"INS": "INS_PAIR", "REP": "REP_PAIR"}.get(row["type"])
        annotated_pair = False
        if pair_type:
            pairs = cand[(cand["type"] == pair_type) & (cand.contig == row["contig"]) & ((cand.start - row["start"]).abs() <= merge_dist)]
            for i in pairs.index:
                for k in ("partners", "partner_identity", "partner_flank_identity", "partner_coverage", "partner_event", "partner_class"):
                    cand.at[i, k] = row.get(k)
                cand.at[i, "alt_reads"] = row["alt_reads"]
                note = f"partner={row['partner_class']} ({row['partners']}, id={row.get('partner_identity')}, cov={row.get('partner_coverage')})"
                cand.at[i, "status"] = (str(cand.at[i, "status"]) + "; " if isinstance(cand.at[i, "status"], str) and cand.at[i, "status"] else "") + note
                annotated_pair = True
        if len(same):
            i = same.index[0]
            reads = set(str(cand.at[i, "reads"]).split(",")) | set(row["reads"].split(","))
            main_support = int(cand.at[i, "support"])
            cand.at[i, "support"] = max(main_support, len(reads)) if row["type"] != "INV" else main_support + len(row["reads"].split(","))
            cand.at[i, "type"] = row["type"]   # BIG_CIGAR_DEL etc. -> DEL
            cand.at[i, "partners"] = row["partners"]; cand.at[i, "alt_reads"] = row["alt_reads"]
            cand.at[i, "partner_identity"] = row.get("partner_identity"); cand.at[i, "partner_flank_identity"] = row.get("partner_flank_identity")
            cand.at[i, "partner_coverage"] = row.get("partner_coverage"); cand.at[i, "partner_event"] = row.get("partner_event")
            cand.at[i, "partner_class"] = row.get("partner_class")
            span = row["spanning_reads"]
            if row["type"] == "DEL":
                span = max(span - main_support, 0)   # reads spanning a deletion breakpoint include the CIGAR carriers
            cand.at[i, "spanning_reads"] = span
            alt = row["alt_reads"] or 0
            cand.at[i, "af"] = round((alt + main_support) / max(alt + main_support + span, 1), 3) if row["type"] == "DEL" else row["af"]
            cand.at[i, "status"] = (str(cand.at[i, "status"]) + "; " if isinstance(cand.at[i, "status"], str) and cand.at[i, "status"] else "") + row["status"]
            n_row += 1
        elif annotated_pair:
            n_pair += 1                # the read-based pair row carries the event
        else:
            n_uncalled += 1            # no read-based row at that site: evidence only, see the docstring
    if fa is not None:
        fa.close()
    log(f"  xcontig: {n_row} attached to read-based rows, {n_pair} to pair rows, "
        f"{n_uncalled} with no read-based row (evidence only, not called)")
    return cand
