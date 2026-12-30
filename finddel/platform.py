"""The platform profile: what depends on the sequencing platform of the reads, in ONE place.

Finddel was written for PacBio HiFi reads. The minimap2 preset used for reads (against a reference, or against other
reads), the identity a read needs to be evidence and the margin that separates a repeat copy from the locus are
properties of the platform, not of the algorithm; a profile names them. "hifi" reproduces the behaviour from before
the profile existed, to the byte; it is the profile when nothing else is asked.

The active profile is process state: `set_active` (the `--platform` option of every command that needs it) switches it
and writes the name to the environment variable FINDDEL_PLATFORM. Forked workers inherit the active profile with the
process; subprocesses (the minimap2 command lines, `finddel run --isolate-stages`, the SLURM wrappers) get it through
the environment variable, which `active()`'s initial value reads. Code asks `active()` at CALL time, never at import
time and never in a default argument, so a switch made after the import is seen.

Sequence-to-sequence presets (asm5 / asm10 / asm20: contigs, walks and elements against each other) do not depend on
the read platform and are not part of a profile.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    map_preset: str          # minimap2 / mappy preset for reads against a reference or against other reads
    map_identity: float      # `map` / `run` / `map-filter` --min-identity: the BAM cutoff
    analysis_identity: float  # `run` --analysis-identity, `signals` / `refine` --min-identity: a read is evidence
    recruit_identity: float  # `extend` --min-identity: a recruited read must agree with the seed at this identity
    allele_identity: float   # `big-events` --allele-identity: inserted sequences below it are different alleles
    repeat_margin: float     # `refine` --repeat-margin: a second locus within this identity of the first = repeat
    error_credit: bool = False  # the read's own predicted error (from its base qualities) is added to an observed identity where one
    #                             is REPORTED or has no confident-base reading: refine's junction identities
    #                             (`signals.quality_evidence_identity`), an SA entry with no loaded `saidentity` table, EST_ID_MEDIAN
    #                             and its header, the `map` / preflight base-quality checks; False = the observed identity alone
    credit_confidence: float = 1.0  # the fraction of a read's predicted error that is credited at a RELATEDNESS bar (hifi: 1.0,
    #                             unused). The prediction is known to about half of itself (the 5 to 95 % half-width of
    #                             observed identity + predicted error, over the predicted error, is 0.42 to 0.61 at every
    #                             quality), so crediting half gives the lower ~95 % bound of the molecule's identity; the
    #                             whole prediction is the estimate and is what is REPORTED (DESIGN "The credit is half of
    #                             the prediction (credit_confidence)")
    confident_q: int = 0        # 0 = off. > 0: an ALIGNMENT RECORD's relatedness value is its identity counted over the aligned
    #                             bases of Phred >= confident_q (`signals.confident_identity`), with no credit added. On ONT R10.4.1
    #                             a read's errors sit at the bases the basecaller marks as uncertain: at Q >= 20 (89 % of the bases)
    #                             host reads show 0.114 % observed error (predicted 0.039 %), the error of a HiFi read, so HiFi's cuts
    #                             apply unchanged; 0.944 of host reads reach 0.995 (observed identity 0.350, half credit 0.674) and
    #                             the AUC host against relative reads is 0.841 (0.645 / 0.710). DESIGN "Alignment records: the
    #                             identity over the confident bases"
    ragged_ends: bool = False   # reads end in a few unaligned bases (adapter remnants, low-quality ends): a terminal
    #                             unplaced stretch below `describe`'s smallest piece is no material (`junction_window`)
    unplaced_ends: bool = False  # reads continue past what their own alignment placed: a terminal soft clip is the other half of a
    #                             chimeric molecule, a continuation into another locus or a junk end (ont R10.4.1: 17 to 24 % of the reads
    #                             of an indel >= 500 bp have a clip >= 300 bp, median 2.9 kb; HiFi 5 to 9 %). The junction graph fits
    #                             the core (the placed bases, its own budget) of a read that no chosen walk explains whole, then
    #                             chooses again (`graph.decide_component`, `graph._fit_form(core=True)`)
    long_tails: bool = False    # read lengths have a long tail, reads several times the median: a side's longest halves
    #                             run far past the reach of min_support parts (`haplotype._reach_parts` cuts them)


PROFILES = {
    "hifi": Profile(name="hifi", map_preset="map-hifi", map_identity=0.98, analysis_identity=0.995,
                    recruit_identity=0.99, allele_identity=0.98, repeat_margin=0.005),
    # "ont": every cut keeps its HiFi value and meaning (the molecule's identity, to the reference or to another
    # molecule) because the statistic compared with it leaves the read's own error out: the identity is read over the
    # bases of Phred >= confident_q (read against reference: one read's confident bases; read against read: the columns
    # where both are confident; finddel/confseq.py, DESIGN "Nanopore R10.4.1: read against read over the both-confident
    # columns"). The bars that still read the observed identity are listed with their measured cost in DESIGN
    # "Nanopore R10.4.1: the bars that still read observed identity".
    "ont": Profile(name="ont", map_preset="lr:hq", map_identity=0.98, analysis_identity=0.995,
                   recruit_identity=0.99, allele_identity=0.98, repeat_margin=0.005, error_credit=True, credit_confidence=0.5,
                   confident_q=20, ragged_ends=True, unplaced_ends=True, long_tails=True),
}

_name = os.environ.get("FINDDEL_PLATFORM", "hifi")
if _name not in PROFILES:
    raise ValueError(f"FINDDEL_PLATFORM={_name!r}: unknown platform, choose from {', '.join(PROFILES)}")
_active = PROFILES[_name]


def active() -> Profile:
    """The profile in force (read it at call time)."""
    return _active


def set_active(name: str) -> Profile:
    """Switch the profile of this process, its forks and (through FINDDEL_PLATFORM) its subprocesses."""
    global _active
    if name not in PROFILES:
        raise ValueError(f"unknown platform {name!r}, choose from {', '.join(PROFILES)}")
    _active = PROFILES[name]
    os.environ["FINDDEL_PLATFORM"] = name
    return _active
