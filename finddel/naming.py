"""Names Finddel writes, and the names it still reads.

The software was called Findel until 2026-12-04. Everything written from then on carries the new name; data written
before (record ids `findel_INS_12`, annotation folders with `findel_sv.*`, `<name>.findel.vcf`, evaluation tables whose
caller is `Findel`) are not rewritten, so every reader takes both forms. This module is the one place that knows the
old name: a reader imports from here instead of spelling either name.

Standard library only (the figure scripts run in an environment without pysam).
"""
import os
import re

PACKAGE = "finddel"
LEGACY_PACKAGE = "findel"
TOOL = "Finddel"
LEGACY_TOOL = "Findel"

ID_PREFIX = "finddel_"
LEGACY_ID_PREFIX = "findel_"
# a record id as vcf_out writes it (finddel_<SVTYPE>_<n>, an allele suffix _a<k> on multi-allele sites), old or new
ID_RE = re.compile(r"findd?el_[A-Za-z]+_\d+(?:_a\d+)?")
_ID_HEAD = re.compile(r"^findd?el_")

VCF_SUFFIX = ".finddel.vcf"
LEGACY_VCF_SUFFIX = ".findel.vcf"
VCF_SUFFIXES = (VCF_SUFFIX, LEGACY_VCF_SUFFIX)

ANNOTATION_PREFIX = "finddel_sv"          # stem of the annotate FASTA; bakta and geNomad name their outputs after it
LEGACY_ANNOTATION_PREFIX = "findel_sv"


def strip_id_prefix(record_id: str) -> str:
    """`finddel_INS_12` / `findel_INS_12` -> `INS_12` (anything else is returned unchanged)."""
    return _ID_HEAD.sub("", record_id)


def normalize_id(record_id: str) -> str:
    """A record id under the current prefix (`findel_INS_12` -> `finddel_INS_12`)."""
    return _ID_HEAD.sub(ID_PREFIX, record_id)


def is_record_id(text: str) -> bool:
    return ID_RE.fullmatch(text) is not None


def strip_vcf_suffix(path: str) -> str:
    """`x/113_C.finddel.vcf` or `x/113_C.findel.vcf` -> `x/113_C` (a path with neither suffix is returned unchanged)."""
    for s in VCF_SUFFIXES:
        if path.endswith(s):
            return path[:-len(s)]
    return path


def find_vcf(stem: str) -> str:
    """The VCF of `stem` (path without the suffix): `<stem>.finddel.vcf` when it exists, else `<stem>.findel.vcf` when
    that exists (a run from before the rename), else the new name (the path a writer would create)."""
    for s in VCF_SUFFIXES:
        if os.path.exists(stem + s):
            return stem + s
    return stem + VCF_SUFFIX


def resolve_vcf(path: str) -> str:
    """`path` itself, except when it ends in one of the two VCF suffixes: then the one that exists (find_vcf). For a path
    written by a script that names the VCF of a case (`<case>/sim.finddel.vcf`) and may meet a case from before the rename."""
    stem = strip_vcf_suffix(path)
    return path if stem == path else find_vcf(stem)


def vcf_globs(stem_pattern: str) -> list:
    """Glob patterns for the VCFs of `stem_pattern`, new name first (`glob.glob` each and concatenate)."""
    return [stem_pattern + s for s in VCF_SUFFIXES]


def annotation_prefix(work_dir: str) -> str:
    """The file stem of an annotation work folder: `findel_sv` when the folder was annotated before the rename (its
    FASTA or its bakta table is there under that name), else `finddel_sv`. A folder never mixes the two: bakta and
    geNomad derive every output name from the stem, so a resumed run must keep the stem it started with."""
    for sub in ("", "bakta"):
        for ext in (".fna", ".tsv"):
            if os.path.exists(os.path.join(work_dir, sub, LEGACY_ANNOTATION_PREFIX + ext)):
                return LEGACY_ANNOTATION_PREFIX
    return ANNOTATION_PREFIX


_TOOL_RE = re.compile(r"(?i:findel)")
_TOOL_CASES = {LEGACY_TOOL: TOOL, LEGACY_TOOL.lower(): TOOL.lower(), LEGACY_TOOL.upper(): TOOL.upper()}


def normalize_tool(name):
    """A caller / arm label or a column name of an evaluation table under the current name: `Findel` -> `Finddel`,
    `Findel_anyfilter` -> `Finddel_anyfilter`, `n_Findel_records` -> `n_Finddel_records`, the lowercase labels of the
    FP tables (`findel`, `findel_refined`) likewise; other callers and non-strings are returned unchanged. A mixed-case
    spelling that no writer produced is left alone. (`Finddel` does not contain `Findel`, so this is idempotent.)"""
    if not isinstance(name, str):
        return name
    return _TOOL_RE.sub(lambda m: _TOOL_CASES.get(m.group(0), m.group(0)), name)


def normalize_frame(df, value_columns=("caller", "arm", "tool")):
    """A pandas DataFrame read from an evaluation table, under the current name: column names, and the values of the
    caller columns that are present. Call it right after reading, so that every key in memory is the new name whatever
    the age of the table."""
    df = df.rename(columns=normalize_tool)
    for c in value_columns:
        if c in df.columns:
            df[c] = df[c].map(normalize_tool)
    return df


def normalize_rows(rows, keys=("caller", "arm", "tool")):
    """The same for rows read with csv.DictReader (a list of dicts; modified in place and returned)."""
    for r in rows:
        for k in keys:
            if k in r:
                r[k] = normalize_tool(r[k])
    return rows


def alias_legacy_package() -> bool:
    """Make `import finddel.<module>` work in a process whose path holds a code snapshot from before the rename (package
    `findel`): the scorers of the regression harness are frozen from the live tree and import the package of the arm
    under test. A no-op (False) when `finddel` is importable or the old package is not either; True when the alias was installed. The modules load from
    the old package's folder under the new name, which is all a scorer needs."""
    import importlib
    import importlib.util
    import sys
    import types
    if PACKAGE in sys.modules:   # the package itself, or the alias of an earlier call (two scorer modules both call this;
        return False             # find_spec on the alias, a module without a spec, raises ValueError)
    if importlib.util.find_spec(PACKAGE) is not None or importlib.util.find_spec(LEGACY_PACKAGE) is None:
        return False
    old = importlib.import_module(LEGACY_PACKAGE)
    pkg = types.ModuleType(PACKAGE)
    pkg.__path__ = list(old.__path__)
    sys.modules[PACKAGE] = pkg
    return True


def _main(argv):
    """`python -m finddel.naming vcf <stem>` prints find_vcf(stem); `... annot <work_dir>` prints annotation_prefix
    (for shell wrappers: the one place that knows the old name is this module)."""
    if len(argv) == 3 and argv[1] == "vcf":
        print(find_vcf(argv[2]))
    elif len(argv) == 3 and argv[1] == "annot":
        print(annotation_prefix(argv[2]))
    else:
        raise SystemExit("usage: python -m finddel.naming vcf <stem> | annot <work_dir>")


if __name__ == "__main__":
    import sys
    _main(sys.argv)
