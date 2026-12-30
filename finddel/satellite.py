"""Phage satellites: the marker vocabulary, the module rule and the judgement shared by `finddel annotate`
(finddel/annotate.py, class `phage_satellite`) and the screen bench/satellite_screen/call_satellites.py, so the two
cannot drift (2026-11-09; rubric in docs/DESIGN.md "Phage satellites among the detected InDels").

A phage satellite is an integrated (or plasmid-form) mobile element that cannot make virions on its own and
parasitizes a helper phage for packaging and transfer (de Sousa et al. 2023 NAR; PICJI: Rossignol et al. 2026).
The unit judged is the SATELLITE MODULE, not the whole element and never its size: the chain of marker genes
(integrase anchors, core markers, regulators, toxin-antitoxin, the weak primase) that starts at an integrase and
continues while two consecutive members are at most CHAIN_GAP genes apart (SatelliteFinder's inter_gene_max_space).
Virion genes never join the chain; they are counted inside the module and in a MARGIN of genes on either side (the
PICI model's forbidden-gene distance). A module with an integrase, >= 2 core marker categories and no virion gene in
reach is a satellite module.

Categories (one per marker profile, markers.tsv of the HMM set built by scripts/build_satellite_markers.sh):
  anchors     int_tyr (Phage_integrase), int_ser (Resolvase, Recombinase)
  core        alpA (Phage_AlpA), prirep (Prim-Pol, PriCT_1/2, D5_N, Pox_D5 = P4 alpha, DnaG-type = Toprim AND
              zf-CHC2 in one protein), terS (Terminase_2, Terminase_4, Phage_Nu1, Phage_term_sma), psu, ogr_delta,
              ash, sid (the P4 subversion module), capsid (Phage_capsid, Phage_cap_E: capsid morphogenesis in PICI,
              the own capsid of cf-PICI)
  support     regulator (HTH_3 = Stl, HTH_17 = MerR), ta (toxin-antitoxin), prirep_weak (AAA_25 alone: it counts as
              the primase-replicase only beside a STRONG marker)
  virion      terL, portal, headtail, tail, holin (forbidden in a satellite module; TerL allowed only in the cf-PICI
              pattern: own capsid + TerL, no tail / portal)
  conjugation relaxase (a mobilizable element, never a satellite), t4ss
  other       toprim, zf_chc2 (combined into prirep per protein), ple (the Vibrio PLE markers, reported only)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

CHAIN_GAP = 10     # max genes between two consecutive module members (SatelliteFinder inter_gene_max_space)
MARGIN = 5         # virion genes within this many genes of the module forbid it (PICI model forbidden distance)
END_GENES = 5      # an anchor within this many genes of an element end sits "at the end" (PICJI label)

ANCHORS = ("int_tyr", "int_ser")
CORE = ("alpA", "prirep", "terS", "psu", "ogr_delta", "ash", "sid", "capsid")
STRONG = ("terS", "psu", "ogr_delta", "ash", "sid", "capsid")      # family-specific: packaging / subversion
SUPPORT = ("regulator", "ta", "prirep_weak")
VIRION_FORBIDDEN = ("portal", "headtail", "tail", "holin", "virion")   # virion = a bakta-named virion gene of no specific kind
MEMBERS = set(ANCHORS) | set(CORE) | set(SUPPORT)
CATEGORIES = set(ANCHORS) | set(CORE) | set(SUPPORT) | set(VIRION_FORBIDDEN) | {"terL", "relaxase", "t4ss", "toprim",
                                                                                 "zf_chc2", "ple"}
# default marker set (data dir; built once by scripts/build_satellite_markers.sh)
MARKER_DIR = "/groups/banfield/projects/multienv/findel/db/satellite_markers"
MARKER_HMMS = os.path.join(MARKER_DIR, "satellite_markers.hmm")
MARKER_TABLE = os.path.join(MARKER_DIR, "markers.tsv")
CUSTOM_IEVALUE = 0.01      # SatelliteFinder model_conf.xml i_evalue_sel
CUSTOM_COVERAGE = 0.4      # SatelliteFinder model_conf.xml coverage_profile


def load_marker_table(path: str = MARKER_TABLE) -> dict:
    """profile name -> (category, cutoff kind 'ga' | 'evalue')."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            r = dict(zip(head, line.rstrip("\n").split("\t")))
            out[r["name"]] = (r["category"], r["cutoff"])
    return out


def read_domtbl(path: str, table: dict, *, ievalue: float = CUSTOM_IEVALUE, coverage: float = CUSTOM_COVERAGE) -> dict:
    """HMMER domtblout -> {protein: {category: set(profile names)}}.

    A hit of a profile with a GA cut-off is taken as the search left it (the search applied the GA threshold); a hit of
    a custom profile (cutoff 'evalue') counts when its i-evalue <= `ievalue` and the aligned part covers >= `coverage`
    of the profile. A protein with Toprim AND zf-CHC2 is a DnaG-type primase: category prirep.
    """
    hits: dict = {}
    if not os.path.exists(path):
        return hits
    for line in open(path):
        if line.startswith("#"):
            continue
        f = line.split()
        if len(f) < 22:
            continue
        prot, qname, qlen = f[0], f[3], int(f[5])
        iev, hfrom, hto = float(f[12]), int(f[15]), int(f[16])
        cat, kind = table.get(qname, (None, None))
        if cat is None:
            continue
        if kind != "ga" and (iev > ievalue or (hto - hfrom + 1) / qlen < coverage):
            continue
        hits.setdefault(prot, {}).setdefault(cat, set()).add(qname)
    for prot, cats in hits.items():
        if "toprim" in cats and "zf_chc2" in cats:
            cats.setdefault("prirep", set()).update(cats["toprim"] | cats["zf_chc2"])
    return hits


# ---------------------------------------------------------------------------------------------------------------
# the product-string fallback: what bakta names reliably when the HMM set did not run or a protein is Pfam-silent
# ---------------------------------------------------------------------------------------------------------------
import re  # noqa: E402

PRODUCT_RE = (
    ("terS", re.compile(r"terminase small|small terminase|small subunit.*terminase|\bTerS\b", re.I)),
    ("terL", re.compile(r"terminase large|large terminase|large subunit.*terminase|\bTerL\b|^terminase$", re.I)),
    ("portal", re.compile(r"portal protein", re.I)),
    # a head-tail connector / adaptor / head closure protein is the head-tail JOINT (cf-PICI core), not a tail gene
    ("tail", re.compile(r"(?<!head-)(?<!head )\btail\b(?!-specific)|tape measure|baseplate|tail (?:tube|sheath|fib)", re.I)),
    ("headtail", re.compile(r"head-tail|head tail|head closure|head completion", re.I)),
    ("holin", re.compile(r"\bholin\b", re.I)),
    # bakta names serine recombinases "Recombinase family protein" / "Resolvase/invertase-type recombinase ..." and
    # tyrosine ones "integrase" / "site-specific recombinase XerC/D" / "tyrosine-type recombinase"
    ("int_ser", re.compile(r"serine recombinase|resolvase|invertase-type recombinase|recombinase family protein|"
                           r"recombinase domain-containing", re.I)),
    ("int_tyr", re.compile(r"\bintegrase\b|site-specific recombinase|tyrosine recombinase|tyrosine-type recombinase", re.I)),
    ("alpA", re.compile(r"\bAlpA\b|excisionase", re.I)),
    ("prirep", re.compile(r"pathogenicity island replication|primase/polymerase|prim-pol|bifunctional DNA primase", re.I)),
    ("psu", re.compile(r"polarity suppression", re.I)),
)
SMALL_TERMINASE_RE = re.compile(r"terminase small|small terminase|small subunit.*terminase|\bTerS\b|"
                                r"\bTerminase_2\b|\bTerminase_4\b|\bPhage_Nu1\b|\bPhage_term_sma\b", re.I)


def product_categories(product: str) -> set:
    """Marker categories a bakta product string names (the fallback beside the HMM categories)."""
    out = set()
    p = product or ""
    if not p or "hypothetical" in p.lower():
        return out
    for cat, rx in PRODUCT_RE:
        if rx.search(p):
            out.add(cat)
    if "int_ser" in out:
        out.discard("int_tyr")
    if "terS" in out:
        out.discard("terL")
    return out


# ---------------------------------------------------------------------------------------------------------------
# the module
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Module:
    anchor: int = -1                 # gene index (0-based) of the integrase the chain started from
    anchor_type: str = ""            # tyr | ser
    anchor_at_end: bool = False      # within END_GENES genes of an element end
    lo: int = -1                     # first and last gene index of the module
    hi: int = -1
    span: tuple = ()                 # (start bp, end bp) of the module on the element
    core: tuple = ()                 # core categories inside (sorted)
    forbidden: int = 0               # virion genes (portal / head-tail / tail / holin / other) inside + MARGIN
    tail_like: int = 0               # of those: tail / holin / other (the genes a cf-PICI never carries)
    terL: int = 0                    # TerL inside + MARGIN
    capsid: int = 0                  # capsid genes inside
    regulators: int = 0
    ta: int = 0
    virion_outside: int = 0          # virion genes (forbidden + TerL) of the element outside the module
    tail_like_outside: int = 0       # of those: tail / holin / other (a cf-PICI has none anywhere in the element)
    cfpici: bool = False             # own capsid + TerL (+ portal / head-tail allowed), no tail / holin in reach

    @property
    def n_core(self) -> int:
        return len(self.core)

    @property
    def n_genes(self) -> int:
        return self.hi - self.lo + 1 if self.hi >= 0 else 0


def satellite_module(cats: list, coords: list = None, *, chain_gap: int = CHAIN_GAP, margin: int = MARGIN):
    """The best satellite module of an element.

    cats:   one set of categories per gene, in gene order (HMM categories + product fallback, already merged)
    coords: optional (start, end) bp per gene, for the span
    -> Module or None when the element has no integrase anchor. The best module has the most core categories, then
    the fewest forbidden genes, then the fewest TerL.
    """
    n = len(cats)
    anchors = [i for i in range(n) if cats[i] & set(ANCHORS)]
    if not anchors:
        return None
    member = [bool(cats[j] & MEMBERS) for j in range(n)]

    def count(idx, cat):
        return sum(1 for j in idx if cat in cats[j])

    best = None
    for i in anchors:
        lo = hi = i
        j = i - 1
        while j >= 0 and lo - j - 1 <= chain_gap:
            if member[j]:
                lo = j
            j -= 1
        j = i + 1
        while j < n and j - hi - 1 <= chain_gap:
            if member[j]:
                hi = j
            j += 1
        idx = list(range(lo, hi + 1))
        marg = list(range(max(0, lo - margin), min(n, hi + margin + 1)))
        core = {c for j in idx for c in cats[j] if c in CORE}
        if any("prirep_weak" in cats[j] for j in idx) and core & set(STRONG):
            core.add("prirep")
        forb = sum(count(marg, c) for c in VIRION_FORBIDDEN)
        tail_like = sum(count(marg, c) for c in ("tail", "holin", "virion"))
        terl = count(marg, "terL")
        caps = count(idx, "capsid")
        outside = [j for j in range(n) if j not in idx]
        m = Module(anchor=i, anchor_type="tyr" if "int_tyr" in cats[i] else "ser",
                   anchor_at_end=(i < END_GENES or i >= n - END_GENES), lo=lo, hi=hi,
                   span=(coords[lo][0], coords[hi][1]) if coords else (),
                   core=tuple(sorted(core)), forbidden=forb, tail_like=tail_like, terL=terl, capsid=caps,
                   regulators=count(idx, "regulator"), ta=count(idx, "ta"),
                   virion_outside=sum(count(outside, c) for c in VIRION_FORBIDDEN) + count(outside, "terL"),
                   tail_like_outside=sum(count(outside, c) for c in ("tail", "holin", "virion")),
                   cfpici=(caps >= 1 and terl >= 1 and tail_like == 0))
        key = (m.n_core, -m.forbidden, -m.terL)
        if best is None or key > best[0]:
            best = (key, m)
    return best[1]


@dataclass
class Judgement:
    satellite: bool = False
    family: str = ""
    confidence: str = ""
    composite: bool = False       # satellite module + a virion module elsewhere in the element
    cargo: bool = False           # module inside an element more than twice its span, remainder without virion genes
    refused: str = ""             # why a module with >= 1 core marker was not called
    notes: list = field(default_factory=list)


def family_of(m: Module, *, seq_len: int = 0, n_relaxase: int = 0, n_t4ss: int = 0) -> str:
    core = set(m.core)
    if core & {"psu", "ogr_delta", "ash", "sid"}:
        return "P4-like"
    if m.cfpici:
        return "cf-PICI"
    if "terS" in core or ("capsid" in core and "prirep" in core):
        return "PICI"
    if {"alpA", "prirep"} <= core and m.anchor_type == "tyr" and m.anchor_at_end and m.virion_outside == 0 \
            and m.forbidden == 0 and m.terL == 0 and n_relaxase == 0 and n_t4ss == 0 and seq_len \
            and m.span and (m.span[1] - m.span[0] + 1) * 2 < seq_len:
        return "PICJI-like"   # a label, never a size rule: the module is a small part of a larger element
    if {"alpA", "prirep"} <= core:
        return "minimal"
    return "int+markers"


def judge_module(m: Module, *, seq_len: int, n_relaxase: int = 0, n_t4ss: int = 0) -> Judgement:
    """The call (docs/DESIGN.md). A satellite module = integrase + >= 2 core marker categories + no virion gene in
    reach (TerL allowed in the cf-PICI pattern); a relaxase makes the element mobilizable, >= 3 T4SS genes an ICE
    (R3 decides). >= 2 virion genes OUTSIDE the module: satellite + helper in one element when the module carries a
    family-specific marker, otherwise the lambdoid prophage layout (regulators + primase at the integrase, virion
    block distal) and no satellite."""
    j = Judgement()
    if m is None:
        return j
    # cf-PICI: own capsid + TerL, portal / head-tail adaptor allowed (SatelliteFinder's cfPICI core), no tail / holin
    virion_ok = (m.forbidden == 0 and m.terL == 0) or (m.cfpici and m.tail_like == 0)
    if m.n_core == 0:
        return j
    fam = family_of(m, seq_len=seq_len, n_relaxase=n_relaxase, n_t4ss=n_t4ss)
    j.family = fam
    if n_relaxase >= 1:
        j.refused = f"{n_relaxase} relaxase / mobilization gene(s): a mobilizable element"
        return j
    if n_t4ss >= 3:
        j.refused = f"{n_t4ss} T4SS genes: an ICE module decides (R3)"
        return j
    if not virion_ok:
        j.refused = (f"{m.forbidden} virion gene(s) within {MARGIN} genes of the module"
                     if m.forbidden else f"{m.terL} large terminase in reach, no cf-PICI pattern (own capsid + TerL, no tail)")
        return j
    if m.n_core < 2:
        j.refused = "one core marker only"
        return j
    if fam == "cf-PICI":
        # the cf-PICI's marker IS a head module (capsid, TerL, portal, adaptor), the genes a prophage's head module
        # carries too; what tells them apart is the tail: a cf-PICI has none anywhere in the element. Head genes
        # just outside the chain belong to it; a tail / holin anywhere makes it a prophage, never a composite.
        if m.tail_like_outside:
            j.refused = (f"cf-PICI pattern but {m.tail_like_outside} tail / holin gene(s) elsewhere in the element: "
                         "a prophage head module, not a cf-PICI")
            return j
    elif m.virion_outside >= 2:
        if fam in ("P4-like", "PICI"):
            j.composite = True
            j.notes.append(f"satellite + helper in one element: {m.virion_outside} virion genes outside the module")
        else:
            j.refused = (f"prophage layout: integrase + regulators + primase at one end, {m.virion_outside} virion "
                         "genes distal, no packaging / subversion marker")
            return j
    elif m.span and seq_len > 2 * (m.span[1] - m.span[0] + 1):
        j.cargo = True
        j.notes.append(f"module {m.span[1] - m.span[0] + 1} bp of a {seq_len} bp element; remainder "
                       + ("without virion genes" if m.virion_outside == 0 else "with one virion-type gene (read by hand)"))
    elif m.virion_outside == 1:
        j.notes.append("one virion-type gene outside the module (read by hand)")
    j.satellite = True
    j.confidence = "high" if (m.n_core >= 3 or set(m.core) & set(STRONG)) else "medium"
    return j
