"""`finddel annotate`: what IS the sequence of each reported InDel?

Rule (shuai, 2026-09-16): once an InDel is called we still do not know what it is. This stage answers three
questions per event: is the sequence a plasmid, a prophage or a transposon/IS; which genes does it carry; what
might those genes do to the host. Minimal core of two tools, both installed on biotite with readable databases:

  bakta   gene content (its v6 database bundles ISFinder, Mob-suite, AMRFinderPlus, Pfam, VFDB, DoriC oriC/oriT)
  geNomad plasmid/virus scores, marker genes, CONJscan and AMR annotations, provirus boundaries
  markers (2026-11-09) pyhmmer search of bakta's proteins against the satellite-marker HMM set (finddel/satellite.py,
          scripts/build_satellite_markers.sh): integrases, AlpA, primase-replicases, small terminase, the P4
          subversion genes, capsid, virion and conjugation markers bakta's Pfam subset lacks; the phage_satellite class

Everything above the two tools is a deterministic rule table (finddel/annotate.py CLASS_RULES). No machine learning,
no scoring model: every call records which rule fired and the counters behind it.

Annotated sequences: the reference segment a DEL removes and the inserted sequence of a resolved INS/REP. Symbolic
<INS>/<REP> records carry no sequence and are skipped; one-sided breakpoint tails (BND) only with --include-bnd.

Coordinates: SV positions are the VCF's, 1-based closed (project rule since 2026-09-15). Gene coordinates are
1-based inclusive inside the annotated sequence, as bakta and geNomad report them.

Outputs
  <out>.profile.tsv  the deliverable to read: one line per SV with class, confidence, key genes and one sentence
  <out>              the full table, one row per SV (machine readable / source data)
  <out>.genes.tsv    optional, one row per gene, the audit trail behind every counter
"""
from __future__ import annotations

import hashlib
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field

from . import naming
from . import satellite as SAT   # the phage-satellite vocabulary, module rule and judgement (shared with the screen)

BAKTA_BIN = "/home/shuaiw/miniconda3/envs/bakta_env/bin/bakta"
# The shared bakta v6 database ships AMRFinderPlus 2024-12-18.1, but the amrfinder binary in bakta_env is 4.2.7
# and refuses any database older than 2025-09-22.2, which aborts the whole bakta run. This directory is the
# shared database symlinked file by file, with amrfinderplus-db pointing at a current AMR database we fetched
# from NCBI (2026-08-07.1). Pass --bakta-db /shared/db/bakta to use the shared one unchanged.
BAKTA_DB = "/groups/banfield/projects/multienv/findel/db/bakta"
GENOMAD_BIN = "genomad"
GENOMAD_DB = "/shared/db/genomad/latest/db"
FASTA_PREFIX = "finddel_sv"  # geNomad has no --prefix: its prefix IS the input file stem, so the name is fixed

CLASSES = ("IS_transposon", "phage_satellite", "prophage", "plasmid", "ICE_conjugative", "defense_island",
           "integrative_element", "other_accessory", "unclassified")
# bakta's accepted alphabet (bakta/io/fasta.py): anything else makes it raise deep inside the run
VALID_BASES = set("ATGCNMRWSYKVHDB")

# ---------------------------------------------------------------------------------------------------------------
# keyword tables. bakta prefixes products with "(pseudo) ", "(5' truncated) ", "(3' truncated) ", "(partial) ",
# so every pattern is used with re.search, never anchored at the start.
# ---------------------------------------------------------------------------------------------------------------
TRANSPOSASE_RE = re.compile(
    r"transposase|\btnp[AB]?\b|\bIS[0-9][0-9A-Za-z_-]*\s+family\b|insertion sequence|\bIS element\b|"
    r"transposon|\bTn[0-9]+\b|DDE[- ]type|\bIstA\b|\bIstB\b|"
    # Pfam short names (bakta reports these only in <prefix>.hypotheticals.tsv)
    r"\bDDE_Tnp\w*|\bHTH_Tnp\w*|\bTransposase\w*|\bY1_Tnp\b|\bY2_Tnp\b|\bMULE\b|\bZn_Tnp\w*|\brve\b", re.I)
INTEGRASE_RE = re.compile(
    r"\bintegrase\b|tyrosine[- ]type recombinase|serine recombinase|site-specific recombinase|\bexcisionase\b|"
    r"\bXis\b|recombinase family protein|\bXer[CD]\b|"
    # Pfam short names use '_' as a separator, which is a word character: \bintegrase\b does NOT match
    # "Integrase_H2C2", so the domain families are spelled out.
    r"\bIntegrase\w*|\bPhage_int_SAM\w*|\bResolvase\b|\bRecombinase\w*|\bArm-DNA-bind\w*|\bZn_ribbon_recom\b", re.I)
# Phage STRUCTURAL genes only: the virion (head, packaging, tail). A prophage call needs these (shuai 2026-09-24:
# "prophage需要有structural gene"). Lysis (holin, endolysin), regulation (cI, antirepressor), the bare word "phage"
# ("Phage protein", "Phage integrase", "phage replisome organizer") and scaffolding proteins are NOT structural: on
# the run2 figure events they made 74 of 144 prophage calls with one "structural" gene. The CORE genes (large
# terminase, portal, major capsid) are the virion hallmarks every tailed phage carries; a prophage call needs at least
# one. The SMALL terminase is not one (2026-11-09): a phage satellite (PICI) carries its own TerS to hijack the
# helper's packaging and never the large terminase, portal or capsid, so TerS is structural but not core
# (satellite.SMALL_TERMINASE_RE is tested before the core regex in tag_gene_sources).
PHAGE_CORE_RE = re.compile(
    r"\bterminase\b|portal protein|major capsid|\bcapsid protein\b|"
    r"\bTerminase\w*|\bTerL_\w+|\bPhage_portal\w*|\bPortal_\w+|\bPhage_prot_Gp6\b|\bPhage_capsid\w*|"
    r"\bMajor_cap\w*|\bPhage_cap_\w+", re.I)
CAPSID_OR_TERL_RE = re.compile(r"capsid|\bPhage_cap\w*|\bMajor_cap\w*|terminase large|large terminase|\bTerL\w*|"
                               r"\bTerminase_[136]\w*|\bGpA_ATPase\b|\bDNA_pack_N\b|^terminase$", re.I)
PHAGE_STRUCT_RE = re.compile(
    PHAGE_CORE_RE.pattern + r"|"
    r"minor capsid|\bprohead protease\b|head maturation protease|head[- ]tail (?:connector|adaptor|joining)|"
    r"head (?:morphogenesis|closure|completion|decoration)|\bneck protein\b|\bHK97 gp10\b|"
    r"major tail|minor tail|tail (?:fib(?:er|re)|tape[- ]measure|sheath|spike|terminator|assembly|tube|length)|"
    r"\bphage tail protein\b|tape[- ]measure|\bbaseplate\b|"
    r"\bPhage_tail\w*|\bPhage_sheath\w*|\bPhage_connect\w*|\bPhage_H_T_join\b|\bPhage_TTP\w*|\bBaseplate_\w+|"
    r"\bPeptidase_S78\b|\bTail_\w+|\bPhage_GPD\b|\bPhage_fiber\w*|\bPhage_min_tail\b|\bPhage_HK97_TLTM\b", re.I)
PHAGE_FALSE_RE = re.compile(
    r"phage shock protein|phage infection protein|phage[- ]resistance|anti[- ]phage|phage abortive|"
    r"phage tail-like bacteriocin|phage-related protein family|\bpspA\b|tail-specific protease", re.I)
# Plasmid MARKER genes: a plasmid replication initiator (Rep) or a plasmid-specific partition system (shuai
# 2026-09-24: "plasmid需要有marker gene"). Chromosomal replication (DnaA / DnaC / DnaB), the chromosomal ParAB-parS
# system (ParA, ParB, Spo0J, "chromosome partitioning"), primases, repair enzymes and phage replication proteins are
# NOT plasmid markers: before, `replication protein` / ParA / ParB matched them.
REPLICATION_RE = re.compile(
    r"plasmid replication|rolling[- ]circle replication|replication initiat\w*(?: protein| factor)?|"
    r"\bRep[ABCE]\b|\brep[ABCE]\d*\b|\bRepA_[NC]\b|\bRep_[0-9]\b|\bRep_trans\b|\bRepL\b|\bIncFII_RepA\b|"
    r"\bParM\b|\bStbA\b|\bSopA\b|\bSopB\b|plasmid partition\w*|plasmid segregation", re.I)
REPLICATION_FALSE_RE = re.compile(
    r"\bDna[ABCDI]\b|chromosom|\bSpo0J\b|\bParB\b|ParB[/-]|primase|helicase|repair|\bphage\b|bacteriophage|"
    r"replisome|\blambda\b|RNA-dependent|\bRdRp\b", re.I)
RELAXASE_RE = re.compile(
    r"\brelaxase\b|\bMob[ACFQ]\b|mobili[sz]ation protein|\bTraI\b|conjugal transfer nickase|\bMOB[A-Z][0-9]?\b|"
    r"DNA relaxase|\bMobA_MobL\b|\bMob_Pre\b|\bRelaxase\b", re.I)
T4SS_RE = re.compile(
    r"conjuga(?:l|tive|tion)|type IV secretion|\bT4SS\b|\bVirB[0-9]{1,2}\b|\bVirD4\b|\btra[A-Z]\b|\btrb[A-Z]\b|"
    r"\bTfc[0-9]{1,2}\b|coupling protein|mating pair formation|\bTcpA\b|"
    r"\bTrbL\b|\bTraG\b|\bCagX\b|\bT4SS\w*|\bTrbI\b", re.I)
DEFENSE_RE = re.compile(
    r"restriction endonuclease|type (?:I|II|III|IV) restriction|restriction[- ]modification|"
    r"(?:DNA|adenine|cytosine)[- ]?(?:specific )?methyltransferase|modification methylase|\bHsd[RMS]\b|"
    r"abortive infection|\bAbi[A-Z]\b|CRISPR[- ]associated|\bCas[0-9]{1,2}\b|\bCsm[0-9]\b|\bCmr[0-9]\b|\bCsx\b|"
    r"toxin[- ]antitoxin|\bantitoxin\b|\bRelBE?\b|\bMaz[EF]\b|\bVap[BC]\b|\bHig[AB]\b|\bParDE\b|\bCcdB\b|"
    r"\bCBASS\b|cyclic (?:GMP-AMP|oligonucleotide)|\bThoeris\b|\bThs[AB]\b|\bZorya\b|\bZor[A-D]\b|"
    r"\bWadjet\b|\bJet[A-D]\b|\bHachiman\b|\bHam[AB]\b|\bSeptu\b|\bPtu[AB]\b|\bLamassu\b|\bLmu[AB]\b|"
    r"\bGabija\b|\bGaj[AB]\b|\bDruantia\b|\bShedu\b|\bBREX\b|\bBrx[A-Z]\b|\bPgl[XZ]\b|\bDnd[A-E]\b|"
    r"\bretron\b|\bArgonaute\b|\bpAgo\b|\bAvs[1-4]\b|gasdermin|\bSIR2\b|\bviperin\b|\bPycsar\b|\bPyc[A-C]\b|"
    r"\bMenshen\b|\bDISARM\b|\bDrm[A-E]\b|\bKiwa\b|\bPrrC\b|"
    r"\bHsd[MRS]_?\w*|\bN6_N4_Mtase\b|\bN6_Mtase\b|\bMethyltransfD12\b|\bEco57I\b|\bRestrct_endonuc\w*|"
    r"\bSIR2\w*|\bAbiEii\b|\bAbiH\b|\bCas[0-9]_\w*", re.I)
AMR_RE = re.compile(
    r"beta-lactamase|\bbla[A-Z]{2,}\b|carbapenemase|aminoglycoside.*(?:transferase|phosphotransferase|"
    r"nucleotidyltransferase)|chloramphenicol acetyltransferase|\bcat[AB][0-9]?\b|tetracycline (?:resistance|efflux)|"
    r"\btet\([A-Z]\)|macrolide.*resistance|\berm\([A-Z]\)|\bvan[A-Z]\b|\bmec[A-C]\b|\bsul[1-4]\b|\bdfr[A-Z][0-9]*\b|"
    r"\bqnr[A-Z]\b|\bmcr-[0-9]\b|multidrug efflux|antibiotic resistance|fosfomycin resistance|"
    r"quaternary ammonium compound resistance|\baac\(|\baph\(|\bant\(|rifampin.*(?:ADP-ribosyl|resistance)", re.I)
METAL_RE = re.compile(
    r"mercuric|\bmer[ABCPRT]\b|arsenical|arsenate reductase|\bars[ABCDHR]\b|copper resistance|\bcop[A-Z]\b|"
    r"cobalt-zinc-cadmium|\bczc[ABCD]\b|cadmium|tellurite resistance|\bter[A-F]\b|silver efflux|\bsil[A-Z]\b|"
    r"\bpco[A-E]\b", re.I)

# CONJscan vocabulary of geNomad's marker metadata (column annotation_conjscan). MPF = mating-pair formation.
CONJ_RELAXASE_RE = re.compile(r"^MOB[A-Z][0-9]?$")
CONJ_T4CP = {"t4cp1", "t4cp2"}
CONJ_MPF_PREFIX = ("T_", "F_", "I_", "G_", "B_", "C_", "FA_", "FATA_")

# A recombinase / integrase / transposase sitting at a terminus of the element is the classic architecture of an
# integrated mobile element: the enzyme sits on the att site at the boundary. Observed on the RHZ contig at 1-2 bp
# from the edge, so the tolerance is generous only to absorb a short spacer (shuai, 2026-09-16).
MOBILITY_EDGE_BP = 500
MOBILITY_TAGS = ("integrase", "transposase", "IS")

GENE_TAGS = ("IS", "transposase", "integrase", "phage_core", "phage_structural", "replication", "relaxase", "t4ss",
             "defense", "amr", "virulence", "metal",
             # the satellite markers (finddel/satellite.py categories, prefixed sat_) and the virion genes a satellite
             # module may not hold (portal / head-tail / tail / holin / any other bakta-named virion gene)
             "sat_int_tyr", "sat_int_ser", "sat_alpA", "sat_prirep", "sat_prirep_weak", "sat_terS", "sat_psu",
             "sat_ogr_delta", "sat_ash", "sat_sid", "sat_capsid", "sat_regulator", "sat_ta", "sat_terL",
             "virion_forbidden")


# ---------------------------------------------------------------------------------------------------------------
# data model
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class SvSeq:
    """One SV whose sequence we annotate. `pos`/`end` are the VCF's 1-based coordinates."""
    sv_id: str
    contig: str
    pos: int
    end: int
    svtype: str
    svlen: int
    inslen: int
    seq_source: str  # reference_deleted_segment | alt_inserted_sequence | bnd_tail
    seq: str
    info: dict
    filt: str
    fasta_id: str = ""


@dataclass
class Feature:
    """One row of bakta's <prefix>.tsv."""
    fasta_id: str
    ftype: str
    start: int
    stop: int
    strand: str
    locus_tag: str
    gene: str
    product: str
    db_xrefs: tuple = ()
    pfam: tuple = ()   # from <prefix>.hypotheticals.tsv: bakta keeps these OUT of the main TSV
    markers: tuple = ()   # satellite-marker categories of the protein (work/markers.domtbl, finddel/satellite.py)


@dataclass
class GenomadGene:
    """One row of geNomad's <prefix>_genes.tsv."""
    fasta_id: str
    gene: str
    start: int
    end: int
    strand: str
    marker: str
    uscg: int
    plasmid_hallmark: int
    virus_hallmark: int
    conjscan: str
    amr: str
    accessions: str
    description: str
    taxname: str


@dataclass
class GenomadTables:
    scores: dict = field(default_factory=dict)     # fasta_id -> (chromosome, plasmid, virus)
    flag: dict = field(default_factory=dict)       # fasta_id -> "virus" | "plasmid"
    summary: dict = field(default_factory=dict)    # fasta_id -> raw summary row
    genes: dict = field(default_factory=dict)      # fasta_id -> [GenomadGene]
    provirus: dict = field(default_factory=dict)   # fasta_id -> [(start, end, n_integrases)]
    ran: bool = False


@dataclass
class Evidence:
    """Everything the rule table is allowed to read. Nothing else."""
    fasta_id: str = ""
    seq_len: int = 0
    gc: float = 0.0
    n_cds: int = 0
    n_hypothetical: int = 0
    coding_bp: int = 0
    n_trna: int = 0
    n_rrna: int = 0
    n_crispr: int = 0
    n_is: int = 0
    is_families: tuple = ()
    n_transposase: int = 0
    n_integrase: int = 0
    n_phage_structural: int = 0    # virion genes (head, packaging, tail); PHAGE_STRUCT_RE
    n_phage_core: int = 0          # of those: terminase, portal, major capsid; PHAGE_CORE_RE
    n_replication: int = 0         # plasmid marker genes: replication initiator or plasmid partition
    n_relaxase: int = 0
    n_t4ss: int = 0
    has_orit: bool = False
    has_oric: bool = False
    n_defense: int = 0
    n_amr: int = 0
    amr_genes: tuple = ()
    n_virulence: int = 0
    virulence_genes: tuple = ()
    n_metal: int = 0
    metal_genes: tuple = ()
    chromosome_score: float = None
    plasmid_score: float = None
    virus_score: float = None
    genomad_flag: str = ""
    gn_plasmid_hallmarks: int = 0
    gn_virus_hallmarks: int = 0
    gn_uscg: int = 0
    gn_marker_enrichment: float = None
    gn_taxonomy: str = ""
    mobility_edge: str = ""        # "" | start | end | both: a mobility gene at a terminus of the element
    mobility_edge_gene: str = ""
    mobility_edge_dist: int = None
    provirus_bp: int = 0
    provirus_coords: tuple = ()
    conjscan_values: tuple = ()
    gn_amr_values: tuple = ()
    gene_symbols: tuple = ()
    top_products: tuple = ()
    pfam_domains: tuple = ()
    key_genes: tuple = ()
    tag_sources: dict = field(default_factory=dict)   # tag -> sources that fired it, for the called_by column
    # the satellite module (finddel/satellite.py): the chain of marker genes from an integrase, judged, not the element
    sat_core: tuple = ()           # core marker categories inside the module
    n_sat_core: int = 0
    sat_module: str = ""           # "start-end" bp of the module on the element
    sat_module_genes: int = 0
    sat_forbidden: int = 0         # virion genes inside the module or within 5 genes of it
    sat_terL: int = 0
    sat_virion_outside: int = 0    # virion genes of the element outside the module
    sat_int_type: str = ""         # tyr | ser: the anchor integrase
    sat_int_at_end: bool = False
    sat_cfpici: bool = False
    sat_satellite: bool = False    # the judgement: a satellite module
    sat_family: str = ""           # P4-like | PICI | cf-PICI | PICJI-like | minimal | int+markers
    sat_confidence: str = ""
    sat_notes: tuple = ()
    sat_refused: str = ""          # why a module with >= 1 core marker was not called
    ran_bakta: bool = False
    ran_genomad: bool = False
    ran_markers: bool = False

    @property
    def coding_density(self) -> float:
        return round(self.coding_bp / self.seq_len, 3) if self.seq_len else 0.0


@dataclass
class Call:
    sv_class: str
    confidence: str
    rule: str
    called_by: str
    evidence: str
    notes: str


# ---------------------------------------------------------------------------------------------------------------
# 1. the sequences to annotate
# ---------------------------------------------------------------------------------------------------------------
def _parse_info(field_str: str) -> dict:
    out = {}
    for kv in field_str.split(";"):
        if not kv:
            continue
        if "=" in kv:
            k, v = kv.split("=", 1)
            out[k] = v
        else:
            out[kv] = True
    return out


def _clean_seq(seq: str, sv_id: str) -> str:
    s = seq.upper().replace("-", "")
    bad = set(s) - VALID_BASES
    if bad:
        raise ValueError(f"{sv_id}: sequence contains bases bakta cannot read: {''.join(sorted(bad))}")
    return s


def load_sv_sequences(vcf: str, ref_fa: str, *, include_bnd: bool = False, min_len: int = 200,
                      log=None) -> list:
    """Reference segment of every DEL and inserted sequence of every resolved INS/REP (plus BND tails on request).

    The VCF is Finddel's own (finddel/vcf_out.py): DEL has POS = anchor base, so the deleted segment is the 1-based
    closed interval [POS+1, END]; INS/REP put anchor + insert in ALT; BND puts the one-sided tail in ALT, one ALT
    per tail allele. Symbolic ALTs (<INS>, <REP>, <DEL>, <INV>) have no sequence here.
    """
    import pysam
    ref = pysam.FastaFile(ref_fa)
    out, skipped = [], {"symbolic": 0, "bnd": 0, "inv": 0, "short": 0}
    for line in open(vcf):
        if line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 8:
            continue
        contig, pos, sv_id, ref_field, alt_field, filt, info_s = f[0], int(f[1]), f[2], f[3], f[4], f[6], f[7]
        info = _parse_info(info_s)
        svtype = info.get("SVTYPE", "")
        end = int(info["END"]) if "END" in info else pos
        svlen = int(info.get("SVLEN", 0) or 0)
        inslen = int(info.get("INSLEN", 0) or 0)
        items = []
        if svtype == "DEL":
            seq = ref.fetch(contig, pos, end)  # 0-based half-open [POS, END) == 1-based [POS+1, END]
            if not alt_field.startswith("<") and len(ref_field) > 1 and len(ref_field) - 1 != len(seq):
                _say(log, f"[finddel annotate] {sv_id}: REF is {len(ref_field)-1} bp but the reference interval is "
                          f"{len(seq)} bp; using the reference interval")
            items.append(("reference_deleted_segment", seq))
        elif svtype in ("INS", "REP"):
            if alt_field.startswith("<"):
                skipped["symbolic"] += 1
                continue
            items.append(("alt_inserted_sequence", alt_field[1:]))  # drop the anchor base
        elif svtype == "BND":
            if not include_bnd:
                skipped["bnd"] += 1
                continue
            for a in alt_field.split(","):
                tail = a.strip(".")
                tail = tail[1:] if a.startswith(ref_field) else tail[:-1]  # side R: REF+tail+. ; side L: .+tail+REF
                if tail:
                    items.append(("bnd_tail", tail))
        else:  # INV and anything else: no novel sequence to annotate
            skipped["inv"] += 1
            continue
        for k, (source, seq) in enumerate(items):
            seq = _clean_seq(seq, sv_id)
            if len(seq) < min_len:
                skipped["short"] += 1
                continue
            sid = sv_id if len(items) == 1 else f"{sv_id}.{k + 1}"
            out.append(SvSeq(sv_id=sid, contig=contig, pos=pos, end=end, svtype=svtype, svlen=svlen, inslen=inslen,
                             seq_source=source, seq=seq, info=info, filt=filt))
    _say(log, f"[finddel annotate] {len(out)} sequences to annotate; skipped "
              f"{skipped['symbolic']} symbolic INS/REP, {skipped['bnd']} BND, {skipped['inv']} INV/other, "
              f"{skipped['short']} shorter than {min_len} bp")
    return out


def assign_fasta_ids(svs: list, log=None) -> None:
    """Record ids for the FASTA the two tools see. Two hard constraints, both silent failures if broken:

    bakta --keep-contig-headers exits on a duplicate id, and geNomad maps a gene back to its sequence with
    gene.rsplit('_', 1)[0], so an id X and an id X_<digits> cannot coexist. On any conflict every record falls
    back to sv0001, sv0002, ... so the mapping stays unambiguous (it is always written to sv_seqs.map.tsv).
    """
    ids = [re.sub(r"[^A-Za-z0-9_.-]", "_", s.sv_id) for s in svs]
    conflict = None
    if len(set(ids)) != len(ids):
        conflict = "duplicate sequence ids"
    else:
        idset = set(ids)
        for i in ids:
            head = i.rsplit("_", 1)[0]
            if "_" in i and i.rsplit("_", 1)[1].isdigit() and head in idset:
                conflict = f"id {i} collides with {head} under geNomad's gene-to-sequence mapping"
                break
    if conflict:
        _say(log, f"[finddel annotate] {conflict}: falling back to sv0001... ids (see sv_seqs.map.tsv)")
        ids = [f"sv{i + 1:04d}" for i in range(len(svs))]
    for s, i in zip(svs, ids):
        s.fasta_id = i


def write_sv_fasta(svs: list, path: str) -> str:
    """Write the FASTA and return its md5 (used to skip a rerun when nothing changed)."""
    h = hashlib.md5()
    with open(path, "w") as fh:
        for s in svs:
            rec = (f">{s.fasta_id} {s.sv_id} {s.svtype} {s.contig}:{s.pos}-{s.end} {s.seq_source} len={len(s.seq)}\n"
                   + "\n".join(s.seq[i:i + 60] for i in range(0, len(s.seq), 60)) + "\n")
            fh.write(rec)
            h.update(rec.encode())
    return h.hexdigest()


def write_map(svs: list, path: str) -> None:
    with open(path, "w") as fh:
        fh.write("sv_id\tfasta_id\tsvtype\tseq_source\tseq_len\tcontig\tpos\tend\n")
        for s in svs:
            fh.write(f"{s.sv_id}\t{s.fasta_id}\t{s.svtype}\t{s.seq_source}\t{len(s.seq)}\t{s.contig}\t{s.pos}\t{s.end}\n")


def _say(log, msg: str) -> None:
    (log or (lambda m: print(m, file=sys.stderr)))(msg)


# ---------------------------------------------------------------------------------------------------------------
# 2./3. the two tools
# ---------------------------------------------------------------------------------------------------------------
def bakta_command(fasta: str, outdir: str, *, db: str = BAKTA_DB, prefix: str = FASTA_PREFIX, threads: int = 8,
                  bakta_bin: str = BAKTA_BIN, tmp_dir: str = None, locus_tag: str = "FINDDEL") -> str:
    """One bakta run over ALL sequences: the 39 GB sqlite plus the DIAMOND database is the entire cost, so a
    per-SV invocation would be catastrophic.

    --keep-contig-headers is mandatory: without it the TSV's Sequence Id becomes contig_1, contig_2, ... and the
    join back to the SV is silently lost. --partial keeps genes that run off the ends of a fragment, which is
    exactly where a transposase or integrase sits when the fragment was cut at an SV breakpoint. bakta finds
    diamond/blastn/cmscan/aragorn/amrfinder with shutil.which, so its env's bin must be on PATH.
    """
    bin_dir = os.path.dirname(bakta_bin)
    tmp = f" --tmp-dir {shlex.quote(tmp_dir)}" if tmp_dir else ""
    return (f"PATH={shlex.quote(bin_dir)}:$PATH {shlex.quote(bakta_bin)} --db {shlex.quote(db)} "
            f"--output {shlex.quote(outdir)} --prefix {shlex.quote(prefix)} --force --keep-contig-headers "
            f"--locus-tag {shlex.quote(locus_tag)} --meta --partial --skip-plot --threads {threads}{tmp} "
            f"{shlex.quote(fasta)}")


def genomad_command(fasta: str, outdir: str, *, db: str = GENOMAD_DB, threads: int = 8, splits: int = 0,
                    genomad_bin: str = GENOMAD_BIN, restart: bool = False) -> str:
    """geNomad end-to-end. No --enable-score-calibration: below 1,000 sequences it silently falls back to a preset.
    --cleanup only removes mmseqs2 / encoded-sequence scratch directories, never a table we parse."""
    sp = f" --splits {splits}" if splits else ""
    rs = " --restart" if restart else ""
    # On biotite `genomad` is a singularity wrapper that runs /opt/conda/bin/genomad with the HOST PATH, so geNomad
    # cannot see mmseqs2 and aragorn, which live in /opt/conda/bin inside the image, and aborts with
    # "these dependencies are missing: mmseqs". PREPEND_PATH puts the image's own bin back in front. The variables
    # are inert when genomad is a plain binary.
    return (f"SINGULARITYENV_PREPEND_PATH=/opt/conda/bin APPTAINERENV_PREPEND_PATH=/opt/conda/bin "
            f"{genomad_bin} end-to-end --cleanup{rs} --threads {threads}{sp} "
            f"{shlex.quote(fasta)} {shlex.quote(outdir)} {shlex.quote(db)}")


def run_markers(faa: str, out: str, hmms: str = SAT.MARKER_HMMS, table_path: str = SAT.MARKER_TABLE, threads: int = 8,
                log=None) -> None:
    """pyhmmer hmmsearch of bakta's proteins against the satellite-marker HMM set -> a HMMER domtblout at `out`.

    Two searches into one table: the Pfam families at their GA cut-offs (bit_cutoffs="gathering"), the custom
    SatelliteFinder profiles (sid, PLE_*: no GA line, a gathering search would raise) at E 0.01; satellite.read_domtbl
    then applies SatelliteFinder's i-evalue 0.01 + 40 % profile coverage to the custom hits. In-process (pyhmmer is a
    Python package of the finddel env; no container, no PATH tricks), about a second for one genome's elements.
    """
    from pyhmmer import easel, hmmer, plan7   # imported here: finddel.cli imports this module for its flag defaults
    table = SAT.load_marker_table(table_path)
    with plan7.HMMFile(hmms) as fh:
        models = list(fh)
    def _name(m):
        return m.name.decode() if isinstance(m.name, bytes) else m.name
    ga = [m for m in models if table.get(_name(m), ("", "ga"))[1] == "ga" and m.cutoffs.gathering_available()]
    ga_names = {m.name for m in ga}
    custom = [m for m in models if m.name not in ga_names]
    tmp = out + ".tmp"
    if os.path.getsize(faa) == 0:
        # bakta found no protein-coding gene on any segment (e.g. a tRNA-only or CRISPR-array DEL): it writes an empty
        # finddel_sv.faa, and pyhmmer cannot open an empty file (format guess / EOFError). Zero proteins = zero hits.
        open(tmp, "wb").close()
        os.replace(tmp, out)
        return
    alphabet = easel.Alphabet.amino()
    with easel.SequenceFile(faa, digital=True, alphabet=alphabet, format="fasta") as sf:   # bakta writes FASTA
        seqs = sf.read_block()
    with open(tmp, "wb") as fh:
        first = True
        for models_, kw in ((ga, dict(bit_cutoffs="gathering")), (custom, dict(E=SAT.CUSTOM_IEVALUE, domE=SAT.CUSTOM_IEVALUE))):
            if not models_:
                continue
            for hits in hmmer.hmmsearch(models_, seqs, cpus=max(1, threads), **kw):
                hits.write(fh, format="domains", header=first)
                first = False
    os.replace(tmp, out)
    _say(log, f"[finddel annotate] markers: {len(ga)} Pfam + {len(custom)} custom profiles against {len(seqs)} proteins -> {out}")


def attach_markers(feats: dict, hits: dict) -> int:
    """Hang the marker categories (satellite.read_domtbl output, keyed by locus tag = the faa record name) on the
    bakta features. -> number of proteins with a category."""
    n = 0
    for flist in feats.values():
        for f in flist:
            cats = hits.get(f.locus_tag)
            if cats:
                f.markers = tuple(sorted(cats))
                n += 1
    return n


def _run(cmd: str, log=None) -> None:
    _say(log, "[finddel annotate] " + cmd)
    subprocess.run(cmd, shell=True, check=True)  # no timeout: SLURM owns the walltime (CLAUDE.md)


def _read_tsv(path: str, comment_prefix: str = None):
    """Yield dicts keyed by the header line. bakta's header line itself starts with '#'."""
    if not os.path.exists(path):
        return
    with open(path) as fh:
        header = None
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if header is None:
                if comment_prefix and line.startswith(comment_prefix):
                    continue
                header = [c.lstrip("#").strip() for c in line.split("\t")]
                continue
            f = line.split("\t")
            f += [""] * (len(header) - len(f))
            yield dict(zip(header, f))


def parse_bakta_tsv(path: str) -> dict:
    """<prefix>.tsv -> {fasta_id: [Feature]}. Five '#' comment lines come first, then a header line that also
    starts with '#': #Sequence Id / Type / Start / Stop / Strand / Locus Tag / Gene / Product / DbXrefs.
    DbXrefs are joined with ', ' (comma AND space)."""
    out = {}
    with open(path) as fh:
        header = None
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if header is None:
                if line.startswith("#Sequence Id"):
                    header = [c.lstrip("#").strip() for c in line.split("\t")]
                continue
            f = line.split("\t")
            f += [""] * (len(header) - len(f))
            r = dict(zip(header, f))
            try:
                start, stop = int(r["Start"]), int(r["Stop"])
            except (ValueError, KeyError):
                continue
            xrefs = tuple(x.strip() for x in r.get("DbXrefs", "").split(",") if x.strip())
            out.setdefault(r["Sequence Id"], []).append(
                Feature(fasta_id=r["Sequence Id"], ftype=r.get("Type", ""), start=start, stop=stop,
                        strand=r.get("Strand", ""), locus_tag=r.get("Locus Tag", ""), gene=r.get("Gene", ""),
                        product=r.get("Product", ""), db_xrefs=xrefs))
    for feats in out.values():
        # coordinate order, a containing feature before the features nested in it (a CRISPR array before its
        # repeat and spacer rows)
        feats.sort(key=lambda x: (x.start, -(x.stop - x.start)))
    return out


def parse_bakta_hypotheticals(path: str) -> dict:
    """<prefix>.hypotheticals.tsv -> {(sequence, start, stop, strand): (pfam short names, ...)}.

    bakta keeps the Pfam hits of proteins it could not name OUT of the main TSV, where they show up as plain
    "hypothetical protein". On novel mobile elements that is most of the sequence, and the domain names
    (Resolvase, Phage_integrase, DDE_Tnp_1, Terminase_1, ...) are the only evidence there is, so they are read
    back in and joined to the features by coordinates.
    Columns: #Sequence Id / Start / Stop / Strand / Locus Tag / Mol Weight / Iso El. Point / Pfam hits / Dbxrefs,
    with "Pfam hits" formatted as "PF09851.14|SHOCT, PF14470.12|bPH_3".
    """
    out = {}
    with open(path) as fh:
        header = None
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if header is None:
                if line.startswith("#Sequence Id"):
                    header = [c.lstrip("#").strip() for c in line.split("\t")]
                continue
            f = line.split("\t")
            f += [""] * (len(header) - len(f))
            r = dict(zip(header, f))
            names = tuple(h.split("|", 1)[1].strip() for h in r.get("Pfam hits", "").split(",")
                          if "|" in h)
            if not names:
                continue
            try:
                out[(r["Sequence Id"], int(r["Start"]), int(r["Stop"]), r["Strand"])] = names
            except (ValueError, KeyError):
                continue
    return out


def attach_pfam(feats: dict, pfam: dict) -> None:
    """Join the hypotheticals table onto the features in place (same coordinates, same bakta run)."""
    for fid, fs in feats.items():
        for i, x in enumerate(fs):
            names = pfam.get((fid, x.start, x.stop, x.strand))
            if names:
                fs[i] = Feature(x.fasta_id, x.ftype, x.start, x.stop, x.strand, x.locus_tag, x.gene, x.product,
                                x.db_xrefs, names)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_genomad(outdir: str, prefix: str = FASTA_PREFIX) -> GenomadTables:
    """Parse the four tables we need.

    aggregated_classification.tsv is the ONLY table holding every sequence: read the scores there. The plasmid and
    virus summaries list only sequences that passed geNomad's post-classification filters, so they set a flag, not
    a score (a sequence under 2,500 bp needs a hallmark gene to reach a summary at all).
    """
    g = GenomadTables()
    agg = os.path.join(outdir, f"{prefix}_aggregated_classification", f"{prefix}_aggregated_classification.tsv")
    for r in _read_tsv(agg):
        g.scores[r["seq_name"]] = (_f(r.get("chromosome_score")), _f(r.get("plasmid_score")), _f(r.get("virus_score")))
    for kind in ("plasmid", "virus"):
        p = os.path.join(outdir, f"{prefix}_summary", f"{prefix}_{kind}_summary.tsv")
        for r in _read_tsv(p):
            g.summary[r["seq_name"]] = r
            if kind == "virus" or r["seq_name"] not in g.flag:
                g.flag[r["seq_name"]] = kind  # virus wins when a sequence is in both
    genes = os.path.join(outdir, f"{prefix}_annotate", f"{prefix}_genes.tsv")
    for r in _read_tsv(genes):
        gene = r.get("gene", "")
        sid = gene.rsplit("_", 1)[0]
        try:
            start, end = int(r.get("start", 0)), int(r.get("end", 0))
        except ValueError:
            start = end = 0
        g.genes.setdefault(sid, []).append(GenomadGene(
            fasta_id=sid, gene=gene, start=start, end=end, strand=r.get("strand", ""),
            marker=r.get("marker", "NA"), uscg=_int(r.get("uscg")), plasmid_hallmark=_int(r.get("plasmid_hallmark")),
            virus_hallmark=_int(r.get("virus_hallmark")), conjscan=_na(r.get("annotation_conjscan")),
            amr=_na(r.get("annotation_amr")), accessions=_na(r.get("annotation_accessions")),
            description=_na(r.get("annotation_description")), taxname=_na(r.get("taxname"))))
    prov = os.path.join(outdir, f"{prefix}_find_proviruses", f"{prefix}_provirus.tsv")
    for r in _read_tsv(prov):
        src = r.get("source_seq", "")
        try:
            g.provirus.setdefault(src, []).append((int(r["start"]), int(r["end"]), _int(r.get("integrases"))))
        except (ValueError, KeyError):
            continue
    g.ran = bool(g.scores or g.genes)
    return g


def _int(x) -> int:
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0


def _na(x) -> str:
    x = (x or "").strip()
    return "" if x in ("NA", "-", "") else x


# ---------------------------------------------------------------------------------------------------------------
# 4. evidence
# ---------------------------------------------------------------------------------------------------------------
def _has_is(feat: Feature) -> bool:
    return any(x.startswith("IS:") for x in feat.db_xrefs)


def _is_names(feat: Feature) -> list:
    return [x.split(":", 1)[1] for x in feat.db_xrefs if x.startswith("IS:")]


def _has_vf(feat: Feature) -> bool:
    return any(x.startswith("VFDB:VFG") for x in feat.db_xrefs)


# where a piece of evidence came from, reported in the called_by column
SRC_GENE = "bakta_gene"      # bakta named the gene or attached an ISFinder / VFDB / oriT cross-reference
SRC_PFAM = "pfam_domain"     # bakta named nothing, the Pfam domain of a "hypothetical protein" did
SRC_GENOMAD = "genomad"      # geNomad: scores, flag, hallmark genes, CONJscan, AMR, provirus, marker description
SRC_HMM = "hmm_marker"       # the satellite-marker HMM set (finddel/satellite.py) hit the protein
SRC_ORDER = (SRC_GENE, SRC_PFAM, SRC_GENOMAD, SRC_HMM)


def satellite_categories(feat: Feature) -> dict:
    """Satellite-marker category -> sources for one protein: the HMM categories attached from work/markers.domtbl
    (SRC_HMM) and the categories bakta's product string names (SRC_GENE, satellite.product_categories)."""
    out = {}
    for c in feat.markers:
        out.setdefault(c, set()).add(SRC_HMM)
    for c in SAT.product_categories(" ".join([feat.product or "", feat.gene]).strip()):
        out.setdefault(c, set()).add(SRC_GENE)
    return out


def gene_module_categories(feat: Feature, tags) -> set:
    """The categories a gene brings to the satellite module (finddel/satellite.py vocabulary): its sat_ tags, the
    specific virion categories of the HMM / product and `virion` for a bakta-named virion gene of no specific kind."""
    cats = {t[4:] for t in tags if t.startswith("sat_")}
    cats |= set(satellite_categories(feat)) & set(SAT.VIRION_FORBIDDEN)
    # the generic virion category only for a gene no marker named at all: a protein the HMM set calls TerS (or a
    # capsid, or TerL) is that, not "some virion gene" because bakta's product also says "terminase"
    if "virion_forbidden" in tags and not cats & (set(SAT.VIRION_FORBIDDEN) | set(SAT.CORE) | {"terL"}):
        cats.add("virion")
    return cats


def tag_gene_sources(feat: Feature, gg: GenomadGene = None) -> dict:
    """Which evidence categories this gene fires, and from which of the three sources each one came."""
    named = " ".join([feat.product or "", feat.gene]).strip()
    dom = " ".join(feat.pfam)
    gdesc = " ".join([gg.description, gg.marker]) if gg else ""
    out = {}

    def fire(tag: str, *hits) -> None:
        src = tuple(s for s, hit in hits if hit)
        if src:
            out[tag] = src

    fire("IS", (SRC_GENE, _has_is(feat)))
    fire("transposase", (SRC_GENE, TRANSPOSASE_RE.search(named)), (SRC_PFAM, dom and TRANSPOSASE_RE.search(dom)),
         (SRC_GENOMAD, gdesc and TRANSPOSASE_RE.search(gdesc)))
    fire("integrase", (SRC_GENE, INTEGRASE_RE.search(named)), (SRC_PFAM, dom and INTEGRASE_RE.search(dom)),
         (SRC_GENOMAD, gdesc and INTEGRASE_RE.search(gdesc)))
    # The marker genes that decide prophage and plasmid are read strictly. A gene bakta NAMED is judged by that name:
    # geNomad's marker description is a profile family label and speaks only for a protein bakta left hypothetical
    # (run2: a named "ATP-dependent Clp protease proteolytic subunit" became a phage gene through its geNomad
    # description). A gene bakta or its Pfam domain calls an integrase / transposase is never a virion gene
    # ("Phage integrase family; Phage portal protein" is one geNomad description).
    hypo = not named or "hypothetical protein" in named.lower()
    marker_gdesc = gdesc if hypo else ""
    mobility_own = any(t and (TRANSPOSASE_RE.search(t) or INTEGRASE_RE.search(t))
                       for t in (named, dom, marker_gdesc)) or _has_is(feat)
    txt = " ".join([named, dom, marker_gdesc])
    if not mobility_own and not PHAGE_FALSE_RE.search(txt):
        small_terminase = SAT.SMALL_TERMINASE_RE.search(txt)   # TerS: structural, never core (a satellite's own gene)
        for tag, rx in (("phage_core", PHAGE_CORE_RE), ("phage_structural", PHAGE_STRUCT_RE)):
            if tag == "phage_core" and small_terminase:
                continue
            fire(tag, (SRC_GENE, rx.search(named)), (SRC_PFAM, dom and rx.search(dom)),
                 (SRC_GENOMAD, marker_gdesc and rx.search(marker_gdesc)))
    # the satellite markers: the HMM categories of the protein plus what bakta's product string names
    for cat, srcs in satellite_categories(feat).items():
        if cat in SAT.VIRION_FORBIDDEN:
            fire("virion_forbidden", *[(s, True) for s in srcs])
        elif "sat_" + cat in GENE_TAGS:
            fire("sat_" + cat, *[(s, True) for s in srcs])
    # a bakta-named virion gene that is neither the small terminase nor a capsid nor the large terminase (tails, tube,
    # sheath, connectors, baseplate...) is forbidden in a satellite module even when the HMM set did not name it
    if "phage_structural" in out and "virion_forbidden" not in out and not SAT.SMALL_TERMINASE_RE.search(txt) \
            and not CAPSID_OR_TERL_RE.search(txt) and not set(feat.markers) & (set(SAT.CORE) | {"terL"}):
        out["virion_forbidden"] = (SRC_GENE,)
    # the replication marker is read from the PRODUCT, not bakta's gene symbol: on run2 the symbol repA sat on
    # "AAA domain-containing protein" / "ATPase" (a partition-type ATPase at best), with nothing about replication
    prod = feat.product or ""
    if not REPLICATION_FALSE_RE.search(" ".join([named, dom, marker_gdesc])):
        fire("replication", (SRC_GENE, REPLICATION_RE.search(prod)), (SRC_PFAM, dom and REPLICATION_RE.search(dom)),
             (SRC_GENOMAD, marker_gdesc and REPLICATION_RE.search(marker_gdesc)))
    fire("relaxase", (SRC_GENE, RELAXASE_RE.search(named)), (SRC_PFAM, dom and RELAXASE_RE.search(dom)),
         (SRC_GENOMAD, gg and CONJ_RELAXASE_RE.match(gg.conjscan)))
    fire("t4ss", (SRC_GENE, T4SS_RE.search(named)), (SRC_PFAM, dom and T4SS_RE.search(dom)),
         (SRC_GENOMAD, gg and gg.conjscan and not CONJ_RELAXASE_RE.match(gg.conjscan)))
    fire("defense", (SRC_GENE, DEFENSE_RE.search(named) or feat.ftype == "crispr"),
         (SRC_PFAM, dom and DEFENSE_RE.search(dom)), (SRC_GENOMAD, gdesc and DEFENSE_RE.search(gdesc)))
    fire("amr", (SRC_GENE, AMR_RE.search(named)), (SRC_PFAM, dom and AMR_RE.search(dom)),
         (SRC_GENOMAD, gg and gg.amr))
    fire("virulence", (SRC_GENE, _has_vf(feat)))
    fire("metal", (SRC_GENE, METAL_RE.search(named)), (SRC_PFAM, dom and METAL_RE.search(dom)))
    return out


def tag_gene(feat: Feature, gg: GenomadGene = None) -> tuple:
    """Which evidence categories this gene fires. The audit trail behind every counter in the full table."""
    return tuple(tag_gene_sources(feat, gg))


def _mobility_at_edge(feats: list, rows: list, seq_len: int):
    """Is the first or the last coding gene of the element a recombinase / integrase / transposase?

    -> (where, label, distance to that terminus in bp). An integrase at an element boundary is independent of read
    support and of geNomad, and it is the strongest single argument that the sequence really is a mobile element
    that inserted here rather than an assembly artefact.
    """
    cds = [(f, r) for f, r in zip(feats, rows) if f.ftype == "cds"]
    if not cds:
        return "", "", None
    hits = []
    for feat, row, side, dist in ((cds[0][0], cds[0][1], "start", cds[0][0].start - 1),
                                  (cds[-1][0], cds[-1][1], "end", seq_len - cds[-1][0].stop)):
        tags = row["tags"].split(";") if row["tags"] else []
        if any(t in MOBILITY_TAGS for t in tags) and 0 <= dist <= MOBILITY_EDGE_BP:
            hits.append((side, row["gene"] or row["product"], dist, feat))
    if not hits:
        return "", "", None
    if len(hits) == 2 and hits[0][3] is not hits[1][3]:
        return "both", " / ".join(h[1] for h in hits), min(h[2] for h in hits)
    side, label, dist, feat = hits[0]
    return side, _label(feat), dist


def _match_genomad(feat: Feature, ggs: list):
    """bakta feature -> the geNomad gene with the largest coordinate overlap (both 1-based inclusive)."""
    best, best_ov = None, 0
    for g in ggs:
        ov = min(feat.stop, g.end) - max(feat.start, g.start) + 1
        if ov > best_ov:
            best, best_ov = g, ov
    return best


def _trim(text: str, n: int = 90) -> str:
    """Shorten on a word boundary, never mid-word (key_genes holds at most five of these)."""
    text = text.strip()
    if len(text) <= n:
        return text
    cut = text[:n].rsplit(" ", 1)[0]
    return (cut or text[:n]) + "..."


def _label(feat: Feature, gg: GenomadGene = None) -> str:
    """Short human label for a gene: bakta's symbol, else its product, else the Pfam domains, else geNomad's marker
    description. "hypothetical protein" is never a useful label, so it is the last resort, not the first."""
    if feat.gene:
        return feat.gene
    p = re.sub(r"^\((?:pseudo|partial|5' truncated|3' truncated)\)\s*", "", feat.product or "").strip()
    if p.lower().startswith("hypothetical"):
        if feat.pfam:
            return "Pfam:" + "/".join(feat.pfam[:2])
        if gg and gg.description:
            return _trim(gg.description)
    return _trim(p)


KEY_TAG_ORDER = ("IS", "transposase", "integrase", "sat_terS", "sat_psu", "sat_sid", "sat_ogr_delta", "sat_ash",
                 "sat_alpA", "sat_prirep", "sat_capsid", "phage_structural", "relaxase", "t4ss", "replication",
                 "defense", "amr", "virulence", "metal")


def collect_evidence(sv: SvSeq, feats: list, gtab: GenomadTables, *, ran_bakta: bool, ran_genomad: bool,
                     ran_markers: bool = False):
    """-> (Evidence, gene rows). Counters come from bakta features joined to geNomad genes; hallmarks, CONJscan
    and geNomad AMR come straight from geNomad (they exist even where bakta called no CDS)."""
    fid = sv.fasta_id
    feats = feats or []
    ggs = gtab.genes.get(fid, [])
    ev = Evidence(fasta_id=fid, seq_len=len(sv.seq), ran_bakta=ran_bakta, ran_genomad=ran_genomad, ran_markers=ran_markers)
    gc = sum(sv.seq.count(b) for b in "GC")
    ev.gc = round(gc / len(sv.seq), 3) if sv.seq else 0.0

    rows, is_families, amr_genes, vf_genes, metal_genes, symbols, products, keyed = [], [], [], [], [], [], [], []
    pfams = []
    tag_counts = dict.fromkeys(GENE_TAGS, 0)
    tag_src = {}
    for k, feat in enumerate(feats, 1):
        gg = _match_genomad(feat, ggs)
        srcs = tag_gene_sources(feat, gg)
        tags = tuple(srcs)
        for t in tags:
            tag_counts[t] += 1
            tag_src.setdefault(t, set()).update(srcs[t])
        if feat.ftype == "cds":
            ev.n_cds += 1
            ev.coding_bp += feat.stop - feat.start + 1
            if "hypothetical protein" in (feat.product or "").lower():
                ev.n_hypothetical += 1
        elif feat.ftype in ("tRNA", "tmRNA"):
            ev.n_trna += 1
        elif feat.ftype == "rRNA":
            ev.n_rrna += 1
        elif feat.ftype == "crispr":
            ev.n_crispr += 1
        elif feat.ftype == "oriT":
            ev.has_orit = True
        elif feat.ftype in ("oriC", "oriV"):
            ev.has_oric = True
        is_families += _is_names(feat)
        lab = _label(feat, gg)
        if feat.gene:
            symbols.append(feat.gene)
        pfams += list(feat.pfam)
        if feat.ftype == "cds" and "hypothetical protein" not in (feat.product or "").lower():
            products.append(re.sub(r"^\((?:pseudo|partial|5' truncated|3' truncated)\)\s*", "", feat.product or ""))
        elif feat.ftype == "cds" and feat.pfam:
            # named by nothing but carrying a domain: the domain IS the annotation here
            products.append("hypothetical protein with " + "/".join(feat.pfam[:3]))
        if "amr" in tags:
            amr_genes.append(lab)
        if "virulence" in tags:
            vf_genes.append(lab)
        if "metal" in tags:
            metal_genes.append(lab)
        if tags:
            keyed.append((min(KEY_TAG_ORDER.index(t) for t in tags if t in KEY_TAG_ORDER) if any(
                t in KEY_TAG_ORDER for t in tags) else 99, lab))
        rows.append(dict(sv_id=sv.sv_id, fasta_id=fid, gene_index=k, start=feat.start, end=feat.stop,
                         strand=feat.strand, feature_type=feat.ftype, locus_tag=feat.locus_tag, gene=feat.gene,
                         product=feat.product, db_xrefs=",".join(feat.db_xrefs),
                         genomad_gene=gg.gene if gg else "", genomad_marker=gg.marker if gg else "",
                         uscg=gg.uscg if gg else "", plasmid_hallmark=gg.plasmid_hallmark if gg else "",
                         virus_hallmark=gg.virus_hallmark if gg else "",
                         annotation_conjscan=gg.conjscan if gg else "", annotation_amr=gg.amr if gg else "",
                         annotation_accessions=gg.accessions if gg else "",
                         annotation_description=gg.description if gg else "", taxname=gg.taxname if gg else "",
                         pfam=";".join(feat.pfam), markers=";".join(sorted(gene_module_categories(feat, tags))),
                         tags=";".join(tags)))

    ev.n_is = tag_counts["IS"]
    ev.is_families = tuple(dict.fromkeys(is_families))
    ev.n_transposase = max(tag_counts["transposase"], tag_counts["IS"])
    ev.n_integrase = tag_counts["integrase"]
    ev.n_phage_structural = tag_counts["phage_structural"]
    ev.n_phage_core = tag_counts["phage_core"]
    ev.n_replication = tag_counts["replication"]
    ev.n_defense = tag_counts["defense"]
    ev.n_virulence = tag_counts["virulence"]
    ev.virulence_genes = tuple(dict.fromkeys(vf_genes))
    ev.n_metal = tag_counts["metal"]
    ev.metal_genes = tuple(dict.fromkeys(metal_genes))
    ev.tag_sources = {t: tuple(x for x in SRC_ORDER if x in v) for t, v in tag_src.items()}
    ev.mobility_edge, ev.mobility_edge_gene, ev.mobility_edge_dist = _mobility_at_edge(feats, rows, ev.seq_len)
    ev.pfam_domains = tuple(dict.fromkeys(pfams))
    ev.gene_symbols = tuple(dict.fromkeys(symbols))
    ev.top_products = tuple(dict.fromkeys(products))[:15]
    ev.key_genes = tuple(dict.fromkeys(l for _, l in sorted(keyed, key=lambda x: x[0]) if l))[:5]
    if not ev.key_genes and pfams:
        # nothing named and nothing tagged: the Pfam domains are the only description this sequence has
        ev.key_genes = tuple("Pfam:" + d for d in dict.fromkeys(pfams))[:5]

    # geNomad, independent of the join
    sc = gtab.scores.get(fid)
    if sc:
        ev.chromosome_score, ev.plasmid_score, ev.virus_score = sc
    ev.genomad_flag = gtab.flag.get(fid, "")
    ev.gn_plasmid_hallmarks = sum(g.plasmid_hallmark for g in ggs)
    ev.gn_virus_hallmarks = sum(g.virus_hallmark for g in ggs)
    ev.gn_uscg = sum(g.uscg for g in ggs)
    srow = gtab.summary.get(fid, {})
    ev.gn_marker_enrichment = _f(srow.get("marker_enrichment"))
    ev.gn_taxonomy = srow.get("taxonomy", "") if ev.genomad_flag == "virus" else ""
    prov = gtab.provirus.get(fid, [])
    ev.provirus_bp = sum(e - s + 1 for s, e, _ in prov)
    ev.provirus_coords = tuple(f"{s}-{e}" for s, e, _ in prov)
    conj = [g.conjscan for g in ggs if g.conjscan]
    ev.conjscan_values = tuple(dict.fromkeys(conj))
    ev.gn_amr_values = tuple(dict.fromkeys(g.amr for g in ggs if g.amr))

    # relaxase / T4SS: bakta products and geNomad's CONJscan vocabulary, whichever sees more
    conj_relax = sum(1 for c in conj if CONJ_RELAXASE_RE.match(c))
    mpf = {c for c in conj if c.startswith(CONJ_MPF_PREFIX) or c == "traU"}
    conj_t4ss = len(mpf) + (1 if "virb4" in conj else 0) + (1 if any(c in CONJ_T4CP for c in conj) else 0)
    for t, n in (("relaxase", conj_relax), ("t4ss", conj_t4ss), ("amr", len(ev.gn_amr_values))):
        if n:
            ev.tag_sources[t] = tuple(x for x in SRC_ORDER if x in set(ev.tag_sources.get(t, ())) | {SRC_GENOMAD})
    ev.n_relaxase = max(tag_counts["relaxase"], conj_relax)
    ev.n_t4ss = max(tag_counts["t4ss"], conj_t4ss)
    ev.n_amr = max(tag_counts["amr"], len(ev.gn_amr_values))
    ev.amr_genes = tuple(dict.fromkeys(amr_genes)) or ev.gn_amr_values

    # the satellite module: judged on the CDS in gene order (finddel/satellite.py), never on the whole element
    cds = [(f, r) for f, r in zip(feats, rows) if f.ftype == "cds"]
    cats = [set(r["markers"].split(";")) - {""} for _, r in cds]
    m = SAT.satellite_module(cats, [(f.start, f.stop) for f, _ in cds])
    if m is not None:
        ev.sat_core, ev.n_sat_core = m.core, m.n_core
        ev.sat_module = f"{m.span[0]}-{m.span[1]}" if m.span else ""
        ev.sat_module_genes, ev.sat_forbidden, ev.sat_terL = m.n_genes, m.forbidden, m.terL
        ev.sat_virion_outside, ev.sat_int_type, ev.sat_int_at_end, ev.sat_cfpici = m.virion_outside, m.anchor_type, m.anchor_at_end, m.cfpici
        j = SAT.judge_module(m, seq_len=ev.seq_len, n_relaxase=ev.n_relaxase, n_t4ss=ev.n_t4ss)
        ev.sat_satellite, ev.sat_family, ev.sat_confidence = j.satellite, j.family, j.confidence
        ev.sat_notes, ev.sat_refused = tuple(j.notes), j.refused
        core_src = set()
        for c in m.core:
            core_src.update(ev.tag_sources.get("sat_" + c, ()))
        ev.tag_sources["sat_core"] = tuple(x for x in SRC_ORDER if x in core_src)
    return ev, rows


# ---------------------------------------------------------------------------------------------------------------
# 5. the rule table (deterministic, first match wins)
# ---------------------------------------------------------------------------------------------------------------
def _ev_str(ev: Evidence, keys: tuple) -> str:
    vals = {"n_is": ev.n_is, "n_transposase": ev.n_transposase, "n_integrase": ev.n_integrase,
            "n_phage_structural": ev.n_phage_structural, "n_phage_core": ev.n_phage_core,
            "n_replication": ev.n_replication,
            "n_relaxase": ev.n_relaxase, "n_t4ss": ev.n_t4ss, "n_defense": ev.n_defense, "n_crispr": ev.n_crispr,
            "n_cds": ev.n_cds, "n_amr": ev.n_amr, "n_virulence": ev.n_virulence, "n_metal": ev.n_metal,
            "seq_len": ev.seq_len, "plasmid_score": ev.plasmid_score, "virus_score": ev.virus_score,
            "chromosome_score": ev.chromosome_score, "genomad_flag": ev.genomad_flag or "-",
            "gn_virus_hallmarks": ev.gn_virus_hallmarks, "gn_plasmid_hallmarks": ev.gn_plasmid_hallmarks,
            "provirus_bp": ev.provirus_bp, "has_orit": int(ev.has_orit), "has_oric": int(ev.has_oric),
            "is_families": ",".join(ev.is_families) or "-",
            "mobility_edge": f"{ev.mobility_edge}@{ev.mobility_edge_dist}bp" if ev.mobility_edge else "-",
            "sat_family": ev.sat_family or "-", "sat_core": ",".join(ev.sat_core) or "-", "n_sat_core": ev.n_sat_core,
            "sat_module": ev.sat_module or "-", "sat_forbidden": ev.sat_forbidden,
            "sat_virion_outside": ev.sat_virion_outside}
    return ";".join(f"{k}={vals.get(k)}" for k in keys)


# counters that exist only because geNomad produced them
GENOMAD_ONLY_KEYS = {"plasmid_score", "virus_score", "chromosome_score", "genomad_flag", "gn_virus_hallmarks",
                     "gn_plasmid_hallmarks", "provirus_bp"}
# counters that come from a bakta feature type or cross-reference, never from a product string
BAKTA_ONLY_KEYS = {"n_is", "is_families", "n_crispr", "has_orit", "has_oric", "n_cds", "seq_len", "n_virulence"}
KEY_TO_TAG = {"n_transposase": "transposase", "n_integrase": "integrase", "n_phage_structural": "phage_structural",
              "n_phage_core": "phage_core",
              "n_replication": "replication", "n_relaxase": "relaxase", "n_t4ss": "t4ss", "n_defense": "defense",
              "n_amr": "amr", "n_metal": "metal", "n_sat_core": "sat_core"}


def called_by(ev: Evidence, keys: tuple) -> str:
    """Which of the three evidence sources actually produced POSITIVE evidence for the class that was called.

    Answers "how was this class decided": geNomad's scores and markers, gene names bakta could assign, or only the
    Pfam domain of a protein bakta left as "hypothetical". On novel metagenomic elements it is usually the last.

    `none` is a real answer and the honest one for `unclassified` and for an `other_accessory` row that fired only
    because geNomad's chromosome score sat just under 0.9 or because most genes were hypothetical: both of those
    are absences of information, not evidence, and crediting geNomad for them (shuai, 2026-09-16) made the call
    look better supported than it is.
    """
    present = {"plasmid_score": ev.plasmid_score, "virus_score": ev.virus_score,
               "chromosome_score": ev.chromosome_score, "genomad_flag": ev.genomad_flag,
               "gn_virus_hallmarks": ev.gn_virus_hallmarks, "gn_plasmid_hallmarks": ev.gn_plasmid_hallmarks,
               "provirus_bp": ev.provirus_bp,
               "n_is": ev.n_is, "is_families": ev.is_families, "n_crispr": ev.n_crispr,
               "has_orit": ev.has_orit, "has_oric": ev.has_oric, "n_virulence": ev.n_virulence}
    src = set()
    for k in keys:
        if k in GENOMAD_ONLY_KEYS:
            if present.get(k):  # a score of None or a count of 0 decided nothing
                src.add(SRC_GENOMAD)
        elif k in KEY_TO_TAG:
            src.update(ev.tag_sources.get(KEY_TO_TAG[k], ()))
        elif k in BAKTA_ONLY_KEYS and k not in ("n_cds", "seq_len") and present.get(k):
            src.add(SRC_GENE)  # a counter sitting at 0 decided nothing either
    return "+".join(x for x in SRC_ORDER if x in src) or "none"


def classify(ev: Evidence) -> Call:
    """Rule order matters. R1 before R2 so a bare IS is not stolen by a stray phage gene (it is guarded by
    'no phage structural gene'). R3 before R4 because geNomad routinely flags ICEs as plasmids: they share the
    MOB and T4SS markers.

    A class is named by its MARKER GENES, never by a composition score alone (shuai, 2026-09-24): a prophage needs
    >= 3 virion genes including a terminase, portal or major capsid (R2); a plasmid needs a replication initiator
    or a plasmid partition gene (R4). geNomad's flag, scores, hallmark counts and provirus calls are reported and
    raise confidence, but they do not make the call: on the run2 figure events 81 of 86 plasmid calls rested on the
    geNomad flag alone, and geNomad's virus hallmarks include Pin-like invertases and RNA polymerases. The old R5
    (one "phage" gene plus a virus score) is gone; such a sequence falls through to the rules below and carries a
    note."""
    notes = []
    cls = rule = None
    conf = "low"
    keys = dec = ()

    if (ev.n_is >= 1 or ev.n_transposase >= 1) and ev.seq_len <= 6000 and ev.n_phage_structural == 0 \
            and ev.n_t4ss < 3 and ev.n_replication == 0:
        cls, rule = "IS_transposon", "R1_is_small"
        conf = "high" if (ev.n_is >= 1 and ev.n_cds <= 4) else "medium"
        keys = ("n_is", "n_transposase", "seq_len", "n_cds", "is_families")
        dec = ("n_is", "n_transposase")
    elif ev.sat_satellite:
        # R1b (2026-11-09): a satellite module = an integrase + >= 2 core marker categories (AlpA, primase-replicase,
        # TerS, Psu / Sid / Ogr-Delta / Ash, capsid morphogenesis) in one chain of marker genes and no virion gene
        # (portal, head-tail, tail, holin, TerL unless the cf-PICI pattern) in or within 5 genes of it; no relaxase
        # (a mobilizable element), < 3 T4SS genes (R3). Before R2: a satellite beside its helper in one element is
        # a satellite with a note, not a prophage. Judged in finddel/satellite.py, never by size.
        cls, rule = "phage_satellite", "R1b_phage_satellite"
        conf = ev.sat_confidence or "medium"
        keys = ("sat_family", "sat_core", "n_sat_core", "sat_module", "sat_forbidden", "sat_virion_outside",
                "n_integrase", "n_relaxase", "n_t4ss")
        dec = ("n_sat_core",)
        notes.extend(ev.sat_notes)
    elif ev.n_phage_core >= 1 and ev.n_phage_structural >= 3:
        cls, rule = "prophage", "R2_prophage_strong"
        conf = "high" if (ev.n_phage_structural >= 5 and (ev.n_integrase >= 1 or ev.genomad_flag == "virus"
                                                          or ev.provirus_bp > 0)) else "medium"
        keys = ("n_phage_core", "n_phage_structural", "n_integrase", "gn_virus_hallmarks", "genomad_flag",
                "virus_score", "provirus_bp")
        dec = ("n_phage_core", "n_phage_structural")
    elif ev.n_t4ss >= 3 and (ev.n_relaxase >= 1 or ev.n_integrase >= 1) and ev.n_phage_structural <= 2:
        cls, rule = "ICE_conjugative", "R3_ice"
        conf = "high" if (ev.n_t4ss >= 5 and ev.n_relaxase >= 1 and ev.n_integrase >= 1) else "medium"
        keys = ("n_t4ss", "n_relaxase", "n_integrase", "has_orit")
        dec = ("n_t4ss", "n_relaxase", "n_integrase")
    elif ev.n_replication >= 1 and (ev.genomad_flag == "plasmid" or (ev.plasmid_score or 0) >= 0.7):
        # a marker gene AND plasmid composition: a rolling-circle Rep (Rep_trans, NicK) beside an integrase with a
        # chromosome-like composition is the Tn916 / IME architecture, not a plasmid (run2: 4 of 9 such calls,
        # plasmid score 0.35-0.55); it stays an integrative element with a note
        cls, rule = "plasmid", "R4_plasmid"
        conf = "high" if ev.genomad_flag == "plasmid" else "medium"
        keys = ("n_replication", "n_relaxase", "has_orit", "has_oric", "genomad_flag", "plasmid_score",
                "gn_plasmid_hallmarks")
        dec = ("n_replication",)
        notes.append("plasmid-derived sequence found integrated in the assembly, not a free replicon")
    elif (ev.n_is >= 1 or ev.n_transposase >= 1) and (
            ev.n_cds <= 3
            or (ev.n_transposase + ev.n_integrase) / max(ev.n_cds, 1) >= 0.5
            or (ev.n_is >= 2 and len(ev.is_families) <= 2)):
        cls, rule = "IS_transposon", "R6_is_dominant"
        conf = "high" if (ev.n_is >= 2 and len(ev.is_families) <= 2) else ("medium" if ev.n_is >= 1 else "low")
        keys = ("n_is", "n_transposase", "n_integrase", "n_cds", "is_families")
        dec = ("n_is", "n_transposase", "n_integrase")
        if ev.n_is >= 2 and len(ev.is_families) <= 2:
            notes.append("two IS copies of the same family: composite transposon")
    elif (ev.n_defense >= 3 or (ev.n_crispr >= 1 and ev.n_defense >= 1)
          or (ev.n_defense >= 2 and ev.n_defense / max(ev.n_cds, 1) >= 0.25)):
        cls, rule = "defense_island", "R7_defense"
        conf = "high" if (ev.n_defense >= 4 or (ev.n_crispr >= 1 and ev.n_defense >= 2)) else "medium"
        keys = ("n_defense", "n_crispr", "n_cds")
        dec = ("n_defense", "n_crispr")
    elif ev.n_cds >= 1 and (ev.n_integrase >= 1 or ev.n_transposase >= 1 or ev.n_relaxase >= 1):
        # a recombinase / integrase / transposase says the sequence moves, but nothing here says what it is. On
        # novel metagenomic elements this is the common case and it is the answer worth reporting: the mobility
        # gene is itself the evidence that the InDel is a real mobile element (shuai, 2026-09-16). A relaxase
        # without a replication initiator or a T4SS is a mobilizable element, mobile too (2026-09-24).
        cls, rule = "integrative_element", "R8_integrative"
        conf = "medium" if ((ev.n_integrase >= 1 or ev.n_relaxase >= 1) and ev.seq_len >= 2000) else "low"
        keys = ("n_integrase", "n_transposase", "n_relaxase", "n_cds", "seq_len", "chromosome_score")
        dec = ("n_integrase", "n_transposase", "n_relaxase")
        notes.append("mobility gene present, element type undetermined")
    elif ev.n_cds >= 1 and (ev.n_amr >= 1 or ev.n_virulence >= 1 or ev.n_metal >= 1 or ev.n_defense >= 1
                            or (ev.chromosome_score is not None and ev.chromosome_score < 0.9)
                            or ev.n_hypothetical / max(ev.n_cds, 1) >= 0.7):
        cls, rule = "other_accessory", "R9_accessory"
        conf = "low"
        keys = ("n_amr", "n_virulence", "n_metal", "n_defense", "chromosome_score")
        # a chromosome score just under 0.9, or a sequence of mostly hypothetical genes, is an absence of
        # information: it is reported in `evidence` but it credits no evidence layer
        dec = ("n_amr", "n_virulence", "n_metal", "n_defense")
    else:
        cls, rule, conf = "unclassified", "R10_none", "low"
        keys, dec = ("n_cds", "chromosome_score", "plasmid_score", "virus_score"), ()  # the fallback decides nothing

    # a satellite-like module the rule refused: said, not called
    if cls != "phage_satellite" and ev.n_sat_core >= 1 and ev.sat_refused:
        notes.append(f"satellite-like module ({', '.join(ev.sat_core)}; {ev.sat_family}) not called: {ev.sat_refused}")
    # what geNomad or a stray virion gene suggested but the marker rule did not accept: said, not called. A
    # satellite's virion genes are its own packaging / capsid module (cf-PICI) or its helper's (composite): the
    # prophage rule was not the one that decided, so the note says where those genes sit instead of "below the rule"
    if cls == "phage_satellite" and ev.n_phage_structural:
        notes.append(f"the satellite module decides before the prophage rule ({ev.n_phage_structural} virion genes, "
                     f"{ev.n_phage_core} terminase/portal/major capsid, {ev.sat_virion_outside} outside the module; "
                     f"geNomad {ev.genomad_flag or 'no flag'})")
    elif cls == "phage_satellite" and (ev.genomad_flag == "virus" or ev.provirus_bp):
        notes.append("geNomad virus flag on an element without virion genes: the satellite's phage-derived genes "
                     "(integrase, primase, small terminase, regulators), not a prophage")
    elif cls != "prophage" and (ev.n_phage_structural or ev.genomad_flag == "virus" or ev.provirus_bp):
        notes.append(f"phage signal below the prophage rule ({ev.n_phage_structural} virion genes, "
                     f"{ev.n_phage_core} terminase/portal/major capsid; geNomad {ev.genomad_flag or 'no flag'}): "
                     f"a prophage needs >= 3 virion genes incl. a terminase, portal or major capsid")
    if cls != "plasmid" and ev.genomad_flag == "plasmid":
        notes.append("geNomad plasmid flag without a replication initiator or plasmid partition gene: not called "
                     "plasmid")
    elif cls != "plasmid" and ev.n_replication:
        notes.append(f"{_plural(ev.n_replication, 'plasmid-type replication/partition gene')} without plasmid "
                     f"composition (geNomad plasmid {ev.plasmid_score if ev.plasmid_score is not None else 'n/a'}): "
                     f"not called plasmid")

    # a mobility gene on the element boundary: independent architectural evidence, worth one confidence level
    MOBILE = ("IS_transposon", "phage_satellite", "ICE_conjugative", "prophage", "integrative_element")
    if ev.mobility_edge and cls in MOBILE:
        conf = {"low": "medium", "medium": "high", "high": "high"}[conf]
        keys = keys + ("mobility_edge",)
        notes.append(f"mobility gene at the {ev.mobility_edge} of the element "
                     f"({ev.mobility_edge_gene}, {ev.mobility_edge_dist} bp from the boundary): "
                     f"the integration architecture itself")

    # global corrections
    if ev.ran_bakta and ev.n_cds == 0:
        cls, rule, conf = "unclassified", "R0_no_orf", "low"
        keys, dec = ("n_cds", "seq_len", "plasmid_score", "virus_score"), ()
        notes = ["no ORF called: too short or too novel to judge, scores alone are not evidence"]
    if not ev.ran_bakta or not ev.ran_genomad:
        if conf == "high":
            conf = "medium"
        notes.append("only geNomad ran" if not ev.ran_bakta else "only bakta ran")
    return Call(sv_class=cls, confidence=conf, rule=rule, called_by=called_by(ev, dec),
                evidence=_ev_str(ev, keys), notes="; ".join(notes))


# ---------------------------------------------------------------------------------------------------------------
# 6. output
# ---------------------------------------------------------------------------------------------------------------
def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def profile_sentence(sv: SvSeq, ev: Evidence, call: Call) -> str:
    """One deterministic sentence per SV: <size> <class> (<confidence>): <structure>; <payload>; <coding>.
    Only counters that exist are spelled out; nothing here is inferred beyond the rule table."""
    size = f"{ev.seq_len / 1000:.1f} kb" if ev.seq_len >= 1000 else f"{ev.seq_len} bp"
    head = f"{size} deleted segment, " if sv.seq_source == "reference_deleted_segment" else f"{size} "
    head += f"{call.sv_class} ({call.confidence})"

    st = []
    if call.sv_class == "IS_transposon":
        if ev.is_families:
            st.append("IS " + ", ".join(ev.is_families[:3]))
        st.append(_plural(ev.n_transposase, "transposase") if ev.n_transposase else "no transposase")
    elif call.sv_class == "phage_satellite":
        st.append(f"{ev.sat_family} satellite module" if ev.sat_family else "satellite module")
        st.append("markers " + ", ".join(ev.sat_core))
        if ev.n_integrase:
            st.append(_plural(ev.n_integrase, "integrase"))
        if ev.sat_module:
            st.append(f"module {ev.sat_module} ({_plural(ev.sat_module_genes, 'gene')})")
        if ev.sat_virion_outside:
            st.append(f"{_plural(ev.sat_virion_outside, 'virion gene')} outside the module (the helper)")
    elif call.sv_class == "prophage":
        if ev.n_integrase:
            st.append(_plural(ev.n_integrase, "integrase"))
        st.append(_plural(ev.n_phage_structural, "phage structural gene"))
        if ev.virus_score is not None:
            st.append(f"geNomad virus {ev.virus_score:.2f}")
        if ev.provirus_bp:
            st.append(f"provirus {ev.provirus_bp / 1000:.1f} kb ({', '.join(ev.provirus_coords[:2])})")
        if ev.gn_taxonomy:
            # geNomad pads the lineage with empty ranks: "Viruses;...;Caudoviricetes;;"
            ranks = [r for r in ev.gn_taxonomy.split(";") if r.strip()]
            if len(ranks) > 1:
                st.append(ranks[-1])
    elif call.sv_class == "ICE_conjugative":
        if ev.n_integrase:
            st.append(_plural(ev.n_integrase, "integrase"))
        if ev.n_relaxase:
            st.append(_plural(ev.n_relaxase, "relaxase"))
        st.append(_plural(ev.n_t4ss, "T4SS gene"))
        if ev.conjscan_values:
            st.append("CONJscan " + ", ".join(ev.conjscan_values[:4]))
    elif call.sv_class == "plasmid":
        if ev.plasmid_score is not None:
            st.append(f"geNomad plasmid {ev.plasmid_score:.2f}")
        if ev.gn_plasmid_hallmarks:
            st.append(_plural(ev.gn_plasmid_hallmarks, "plasmid hallmark gene"))
        if ev.n_replication:
            st.append(_plural(ev.n_replication, "replication/partition gene"))
        if ev.has_orit:
            st.append("oriT")
        if ev.has_oric:
            st.append("origin of replication")
    elif call.sv_class == "defense_island":
        st.append(_plural(ev.n_defense, "defense gene"))
        if ev.n_crispr:
            st.append(_plural(ev.n_crispr, "CRISPR array"))
    elif call.sv_class == "integrative_element":
        if ev.n_integrase:
            st.append(_plural(ev.n_integrase, "integrase/recombinase"))
        if ev.n_transposase:
            st.append(_plural(ev.n_transposase, "transposase"))
        if ev.pfam_domains:
            st.append("domains " + ", ".join(ev.pfam_domains[:4]))
        if ev.plasmid_score is not None:
            st.append(f"geNomad plasmid {ev.plasmid_score:.2f} / virus {ev.virus_score:.2f}")
    else:
        for n, w in ((ev.n_integrase, "integrase"), (ev.n_transposase, "transposase"),
                     (ev.n_phage_structural, "phage structural gene"), (ev.n_defense, "defense gene")):
            if n:
                st.append(_plural(n, w))
        if ev.pfam_domains:
            st.append("domains " + ", ".join(ev.pfam_domains[:4]))
        if not st and ev.chromosome_score is not None:
            st.append(f"geNomad chromosome {ev.chromosome_score:.2f}")
        if not st:
            st.append("no marker gene")
    if ev.mobility_edge:
        where = "both ends" if ev.mobility_edge == "both" else f"the {ev.mobility_edge}"
        st.append(f"mobility gene at {where} of the element ({ev.mobility_edge_dist} bp from the boundary)")
    if ev.n_trna:
        st.append(_plural(ev.n_trna, "tRNA"))

    pay = []
    if ev.n_amr:
        pay.append("AMR " + (", ".join(ev.amr_genes[:3]) if ev.amr_genes else str(ev.n_amr)))
    if ev.n_virulence:
        pay.append("virulence " + (", ".join(ev.virulence_genes[:3]) if ev.virulence_genes else str(ev.n_virulence)))
    if ev.n_metal:
        pay.append("metal resistance " + (", ".join(ev.metal_genes[:3]) if ev.metal_genes else str(ev.n_metal)))
    payload = "; payload " + ", ".join(pay) if pay else "; no AMR/virulence/metal gene"

    if ev.ran_bakta:
        coding = f"; {_plural(ev.n_cds, 'CDS')}"
        if ev.n_cds:
            coding += f" ({ev.n_hypothetical} hypothetical)"
    else:
        coding = "; bakta not run"
    return f"{head}: {', '.join(st)}{payload}{coding}"


PROFILE_COLUMNS = ("sv_id", "svtype", "contig", "pos", "size_kb", "af", "support", "sv_class", "confidence",
                   "called_by", "mobility_edge", "key_genes", "profile")

COLUMNS = (
    # A: the SV, straight from the VCF
    "sv_id", "contig", "pos", "end", "svtype", "svlen", "inslen", "support", "spanning", "alt_reads", "af",
    "id_median", "id_min", "id_max", "status", "lower_bound", "filter", "reads",
    # B: the annotated sequence
    "fasta_id", "seq_source", "seq_len", "gc",
    # C: the call
    "sv_class", "confidence", "rule", "called_by", "evidence", "notes",
    # D: geNomad
    "gn_chromosome_score", "gn_plasmid_score", "gn_virus_score", "gn_flag", "gn_n_plasmid_hallmarks",
    "gn_n_virus_hallmarks", "gn_n_uscg", "gn_marker_enrichment", "gn_taxonomy", "gn_provirus_bp",
    "gn_provirus_coords", "gn_conjscan_genes", "gn_amr_genes",
    # E: bakta content
    "n_cds", "n_hypothetical", "coding_density", "n_trna", "n_rrna", "n_crispr", "n_is", "is_families",
    "mobility_edge", "mobility_edge_gene", "mobility_edge_dist",
    "n_transposase", "n_integrase", "n_phage_structural", "n_replication", "n_relaxase", "n_t4ss", "has_orit",
    "has_oric", "n_defense", "n_amr", "amr_genes", "n_virulence", "virulence_genes", "n_metal",
    # E2: the satellite module (finddel/satellite.py)
    "sat_family", "sat_core", "n_sat_core", "sat_module", "sat_forbidden", "sat_virion_outside",
    # F: for a human
    "gene_symbols", "top_products", "pfam_domains",
)

GENE_COLUMNS = ("sv_id", "fasta_id", "gene_index", "start", "end", "strand", "feature_type", "locus_tag", "gene",
                "product", "pfam", "markers", "db_xrefs", "genomad_gene", "genomad_marker", "uscg", "plasmid_hallmark",
                "virus_hallmark", "annotation_conjscan", "annotation_amr", "annotation_accessions",
                "annotation_description", "taxname", "tags")


def _j(xs) -> str:
    return ";".join(str(x) for x in xs)


def build_rows(sv: SvSeq, ev: Evidence, call: Call) -> tuple:
    i = sv.info
    full = {
        "sv_id": sv.sv_id, "contig": sv.contig, "pos": sv.pos, "end": sv.end, "svtype": sv.svtype,
        "svlen": sv.svlen, "inslen": sv.inslen or "", "support": i.get("SUPPORT", ""),
        "spanning": i.get("SPANNING", ""), "alt_reads": i.get("ALT_READS", ""), "af": i.get("AF", ""),
        "id_median": i.get("ID_MEDIAN", ""), "id_min": i.get("ID_MIN", ""), "id_max": i.get("ID_MAX", ""),
        "status": i.get("STATUS", ""), "lower_bound": 1 if "LOWER_BOUND" in i else 0, "filter": sv.filt,
        "reads": i.get("READS", ""),
        "fasta_id": sv.fasta_id, "seq_source": sv.seq_source, "seq_len": ev.seq_len, "gc": ev.gc,
        "sv_class": call.sv_class, "confidence": call.confidence, "rule": call.rule, "called_by": call.called_by,
        "evidence": call.evidence, "notes": call.notes,
        "gn_chromosome_score": _n(ev.chromosome_score), "gn_plasmid_score": _n(ev.plasmid_score),
        "gn_virus_score": _n(ev.virus_score), "gn_flag": ev.genomad_flag,
        "gn_n_plasmid_hallmarks": ev.gn_plasmid_hallmarks, "gn_n_virus_hallmarks": ev.gn_virus_hallmarks,
        "gn_n_uscg": ev.gn_uscg, "gn_marker_enrichment": _n(ev.gn_marker_enrichment), "gn_taxonomy": ev.gn_taxonomy,
        "gn_provirus_bp": ev.provirus_bp, "gn_provirus_coords": _j(ev.provirus_coords),
        "gn_conjscan_genes": _j(ev.conjscan_values), "gn_amr_genes": _j(ev.gn_amr_values),
        "n_cds": ev.n_cds, "n_hypothetical": ev.n_hypothetical, "coding_density": ev.coding_density,
        "n_trna": ev.n_trna, "n_rrna": ev.n_rrna, "n_crispr": ev.n_crispr, "n_is": ev.n_is,
        "is_families": _j(ev.is_families),
        "mobility_edge": ev.mobility_edge, "mobility_edge_gene": ev.mobility_edge_gene,
        "mobility_edge_dist": _n(ev.mobility_edge_dist),
        "n_transposase": ev.n_transposase, "n_integrase": ev.n_integrase,
        "n_phage_structural": ev.n_phage_structural, "n_replication": ev.n_replication,
        "n_relaxase": ev.n_relaxase, "n_t4ss": ev.n_t4ss, "has_orit": int(ev.has_orit),
        "has_oric": int(ev.has_oric), "n_defense": ev.n_defense, "n_amr": ev.n_amr,
        "amr_genes": _j(ev.amr_genes), "n_virulence": ev.n_virulence, "virulence_genes": _j(ev.virulence_genes),
        "n_metal": ev.n_metal,
        "sat_family": ev.sat_family, "sat_core": _j(ev.sat_core), "n_sat_core": ev.n_sat_core,
        "sat_module": ev.sat_module, "sat_forbidden": ev.sat_forbidden, "sat_virion_outside": ev.sat_virion_outside,
        "gene_symbols": _j(ev.gene_symbols), "top_products": _j(ev.top_products),
        "pfam_domains": _j(ev.pfam_domains),
    }
    prof = {
        "sv_id": sv.sv_id, "svtype": sv.svtype, "contig": sv.contig, "pos": sv.pos,
        "size_kb": round(ev.seq_len / 1000, 1), "af": i.get("AF", ""), "support": i.get("SUPPORT", ""),
        "sv_class": call.sv_class, "confidence": call.confidence, "called_by": call.called_by,
        "mobility_edge": f"{ev.mobility_edge}({ev.mobility_edge_dist}bp)" if ev.mobility_edge else "",
        "key_genes": _j(ev.key_genes),
        "profile": profile_sentence(sv, ev, call),
    }
    return full, prof


def _n(x):
    return "" if x is None else x


def write_tables(full_rows: list, prof_rows: list, gene_rows: list, out_tsv: str, profile_tsv: str,
                 genes_tsv: str = None):
    import pandas as pd
    full = pd.DataFrame(full_rows, columns=list(COLUMNS))
    full.to_csv(out_tsv, sep="\t", index=False)
    prof = pd.DataFrame(prof_rows, columns=list(PROFILE_COLUMNS))
    prof.to_csv(profile_tsv, sep="\t", index=False)
    if genes_tsv:
        pd.DataFrame(gene_rows, columns=list(GENE_COLUMNS)).to_csv(genes_tsv, sep="\t", index=False)
    return prof


# ---------------------------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------------------------
def annotate(vcf: str, ref_fa: str, out_tsv: str, *, workdir: str = None, threads: int = 8, genes_out: str = None,
             include_bnd: bool = False, min_len: int = 200, bakta_bin: str = BAKTA_BIN, bakta_db: str = BAKTA_DB,
             genomad_bin: str = GENOMAD_BIN, genomad_db: str = GENOMAD_DB, genomad_splits: int = 0,
             skip_bakta: bool = False, skip_genomad: bool = False, rerun_bakta: bool = False,
             rerun_genomad: bool = False, skip_markers: bool = False, marker_hmms: str = SAT.MARKER_HMMS,
             marker_table: str = SAT.MARKER_TABLE, rerun_markers: bool = False, log=None):
    """Extract the InDel sequences, run bakta and geNomad once over all of them, classify, write the tables.

    Resumable: the FASTA is only rewritten when its content changed, and bakta (the expensive step, its cost is
    the database, not the input) is skipped when its TSV is newer than the FASTA. geNomad resumes on its own from
    the input md5 plus its parameters. Parsing, classification and the tables are always redone; they are
    sub-second and they are the part that keeps changing.
    """
    svs = load_sv_sequences(vcf, ref_fa, include_bnd=include_bnd, min_len=min_len, log=log)
    return annotate_sequences(svs, out_tsv, workdir=workdir, threads=threads, genes_out=genes_out, bakta_bin=bakta_bin,
                              bakta_db=bakta_db, genomad_bin=genomad_bin, genomad_db=genomad_db,
                              genomad_splits=genomad_splits, skip_bakta=skip_bakta, skip_genomad=skip_genomad,
                              rerun_bakta=rerun_bakta, rerun_genomad=rerun_genomad, skip_markers=skip_markers,
                              marker_hmms=marker_hmms, marker_table=marker_table, rerun_markers=rerun_markers, log=log)


def annotate_sequences(svs: list, out_tsv: str, *, workdir: str = None, threads: int = 8, genes_out: str = None,
                       bakta_bin: str = BAKTA_BIN, bakta_db: str = BAKTA_DB, genomad_bin: str = GENOMAD_BIN,
                       genomad_db: str = GENOMAD_DB, genomad_splits: int = 0, skip_bakta: bool = False,
                       skip_genomad: bool = False, rerun_bakta: bool = False, rerun_genomad: bool = False,
                       skip_markers: bool = False, marker_hmms: str = SAT.MARKER_HMMS,
                       marker_table: str = SAT.MARKER_TABLE, rerun_markers: bool = False, log=None):
    """`annotate` from the sequences on: bakta, geNomad and the satellite markers once over `svs` (a list of SvSeq),
    the same rules, the same tables. Split out 2026-11-15 so that sequences that are no VCF record (the elements
    assembled by finddel/seedwalk.py, a host window around a seed) are classified by the one rule set; `annotate`
    is `load_sv_sequences` + this, and its behaviour is unchanged."""
    work = workdir or out_tsv + ".work"
    os.makedirs(work, exist_ok=True)
    for d in (os.path.dirname(os.path.abspath(out_tsv)),):
        os.makedirs(d, exist_ok=True)
    # one stem per work folder: a folder annotated before the rename holds finddel_sv.* (the old stem, naming.py); bakta and
    # geNomad derive every output name from it, so a rerun there reuses those files and keeps the stem
    stem = naming.annotation_prefix(work)
    fasta = os.path.join(work, stem + ".fna")
    bakta_dir, genomad_dir = os.path.join(work, "bakta"), os.path.join(work, "genomad")

    if not svs:
        _say(log, "[finddel annotate] nothing to annotate")
        return write_tables([], [], [], out_tsv, _profile_path(out_tsv), genes_out)
    assign_fasta_ids(svs, log=log)
    write_map(svs, os.path.join(work, "sv_seqs.map.tsv"))

    tmp = fasta + ".tmp"
    new_md5 = write_sv_fasta(svs, tmp)
    old_md5 = _md5(fasta) if os.path.exists(fasta) else None
    if old_md5 == new_md5:
        os.remove(tmp)
        _say(log, f"[finddel annotate] {fasta} unchanged ({len(svs)} records)")
    else:
        os.replace(tmp, fasta)
        _say(log, f"[finddel annotate] wrote {fasta} ({len(svs)} records, "
                  f"{sum(len(s.seq) for s in svs) / 1000:.1f} kb)")

    bakta_tsv = os.path.join(bakta_dir, stem + ".tsv")
    ran_bakta = False
    if skip_bakta:
        _say(log, "[finddel annotate] --skip-bakta: not running bakta")
    elif not rerun_bakta and _fresh(bakta_tsv, fasta):
        _say(log, f"[finddel annotate] reusing {bakta_tsv} (newer than the FASTA; --rerun-bakta to force)")
    else:
        tmp_dir = os.path.join(work, "tmp")
        os.makedirs(bakta_dir, exist_ok=True)
        os.makedirs(tmp_dir, exist_ok=True)  # bakta refuses to start when --tmp-dir does not exist
        _run(bakta_command(fasta, bakta_dir, db=bakta_db, prefix=stem, threads=threads, bakta_bin=bakta_bin,
                           tmp_dir=tmp_dir), log=log)
    feats = parse_bakta_tsv(bakta_tsv) if os.path.exists(bakta_tsv) else {}
    hyp = os.path.join(bakta_dir, stem + ".hypotheticals.tsv")
    if feats and os.path.exists(hyp):
        attach_pfam(feats, parse_bakta_hypotheticals(hyp))
    ran_bakta = bool(feats)
    if not ran_bakta:
        _say(log, "[finddel annotate] no bakta annotation available: gene content columns stay empty")

    # the satellite markers on bakta's proteins (finddel/satellite.py); resumable like bakta, a no-op without them
    faa = os.path.join(bakta_dir, stem + ".faa")
    markers_tbl = os.path.join(work, "markers.domtbl")
    ran_markers = False
    if skip_markers:
        _say(log, "[finddel annotate] --skip-markers: not searching the satellite markers")
    elif not ran_bakta or not os.path.exists(faa):
        _say(log, f"[finddel annotate] no bakta proteins ({stem}.faa): satellite markers not searched")
    elif not os.path.exists(marker_hmms) or not os.path.exists(marker_table):
        _say(log, f"[finddel annotate] satellite-marker HMM set missing ({marker_hmms}): not searched; "
                  "scripts/build_satellite_markers.sh builds it")
    else:
        if not rerun_markers and _fresh(markers_tbl, faa):
            _say(log, f"[finddel annotate] reusing {markers_tbl} (newer than the proteins; --rerun-markers to force)")
        else:
            run_markers(faa, markers_tbl, marker_hmms, marker_table, threads=threads, log=log)
        n = attach_markers(feats, SAT.read_domtbl(markers_tbl, SAT.load_marker_table(marker_table)))
        ran_markers = True
        _say(log, f"[finddel annotate] satellite markers on {n} proteins")

    if skip_genomad:
        _say(log, "[finddel annotate] --skip-genomad: not running geNomad")
    else:
        os.makedirs(genomad_dir, exist_ok=True)
        _run(genomad_command(fasta, genomad_dir, db=genomad_db, threads=threads, splits=genomad_splits,
                             genomad_bin=genomad_bin, restart=rerun_genomad), log=log)
    gtab = parse_genomad(genomad_dir, stem)
    if not gtab.ran:
        _say(log, "[finddel annotate] no geNomad output available: plasmid/virus columns stay empty")

    full_rows, prof_rows, gene_rows = [], [], []
    for sv in svs:
        ev, rows = collect_evidence(sv, feats.get(sv.fasta_id, []), gtab, ran_bakta=ran_bakta, ran_genomad=gtab.ran,
                                    ran_markers=ran_markers)
        call = classify(ev)
        f_row, p_row = build_rows(sv, ev, call)
        full_rows.append(f_row)
        prof_rows.append(p_row)
        gene_rows += rows

    prof = write_tables(full_rows, prof_rows, gene_rows, out_tsv, _profile_path(out_tsv), genes_out)
    _say(log, f"[finddel annotate] wrote {out_tsv} ({len(full_rows)} rows, {len(COLUMNS)} columns), "
              f"{_profile_path(out_tsv)}" + (f", {genes_out} ({len(gene_rows)} genes)" if genes_out else ""))
    counts = {}
    for r in full_rows:
        counts[r["sv_class"]] = counts.get(r["sv_class"], 0) + 1
    _say(log, "[finddel annotate] classes: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    return prof


def _profile_path(out_tsv: str) -> str:
    base = out_tsv[:-4] if out_tsv.endswith(".tsv") else out_tsv
    return base + ".profile.tsv"


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fresh(produced: str, source: str) -> bool:
    return (os.path.exists(produced) and os.path.getsize(produced) > 0
            and os.path.getmtime(produced) >= os.path.getmtime(source))
